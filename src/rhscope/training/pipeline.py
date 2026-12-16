"""Composable probe-training pipeline.

The procedural :func:`train_probe` function wraps a fixed sequence of
stages: validate + split the data, resolve candidate layers, extract
activations, fit a probe per layer, select the best by val AUROC, and
finalise the metadata. Those stages have always been there - they just
lived inline in one 200-line function with no seams between them.

This module exposes them as named, swappable stages composed by a
:class:`ProbePipeline`. The design is sklearn-flavoured:

- Each stage is a small class with a ``name`` and a ``run(ctx)`` method.
- The pipeline carries a tuple of stages and runs them in order.
- Users extend by **composition**, not inheritance:

  .. code-block:: python

      from rhscope.training import ProbePipeline, train_probe_default

      pipe = ProbePipeline.default().insert_after(
          "extract_acts",
          WhitenActivations(fit_on="train"),
      )
      result = pipe.run(model, tokenizer, examples, cfg=TrainProbeConfig(...))

- Observers plug in via :class:`ProbeCallback` - inherit the base and
  override only the hooks you care about. Callbacks never mutate control
  flow; they only observe.
- The shared :class:`RunContext` is a typed dataclass. Stages write into
  their own fields; later stages are read-only on earlier ones.

What this is NOT:

- HF-Trainer-style callbacks with a ``TrainerControl`` object. Probe
  training is minutes-to-hours of eval-style compute - there is no loop
  to short-circuit, so callbacks stay as read-only observers.
- Lightning-style subclassing (``class MyRun(ProbePipeline): def
  extract(...)``). Subclassing-to-override breaks composition and makes
  grid drivers subclass per variant. Stage replacement wins.
- A DAG framework. The fan-out over candidate layers is one stage's
  internal loop; promoting it to Kedro/Prefect/FeatureUnion is
  scope-creep for an in-process computation.

The three extension stories the library documents:

1. **Add a new probe type** - continue to use the ``Probe`` registry;
   the ``FitLayers`` stage dispatches via :func:`Probe.from_kwargs` and
   needs no edit.
2. **Insert feature preprocessing** -
   ``pipe.insert_after("extract_acts", WhitenActivations(...))``.
3. **Replace layer selection** -
   ``pipe.replace("fit_layers", FixedLayerSelector(layer=18))`` or
   write a custom :class:`Stage` subclass.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import torch

from rhscope.activations import PoolingStrategy, extract_activations
from rhscope.metadata import ProbeMetadata
from rhscope.metrics import auroc

# Import every concrete probe module so each subclass registers itself
# in ``Probe._REGISTRY`` at import time. ``FitLayers`` dispatches via
# the registry, so these imports double as the plug-in discovery list.
from rhscope.probes.base import Probe
from rhscope.probes.dom import DoMProbe  # noqa: F401 - registration side-effect
from rhscope.probes.logistic import LogisticProbe  # noqa: F401 - registration side-effect
from rhscope.probes.mlp import MLPProbe  # noqa: F401 - registration side-effect
from rhscope.probes.online import OnlineProbe  # noqa: F401 - registration side-effect
from rhscope.training.data import HackExample, hash_examples, split_hack_clean, train_val_split
from rhscope.training.layer_select import candidate_layers

logger = logging.getLogger(__name__)

# ``probe_type`` is the registry discriminator, resolved at runtime via
# :meth:`Probe._registry_snapshot`. We alias ``str`` here rather than a
# ``Literal`` of the shipped built-ins so that user-registered probe
# subclasses (``class MyProbe(Probe): probe_type = "my_probe"``) typecheck
# through ``train_probe(probe_type=...)`` and ``TrainProbeConfig`` without
# requiring a core-schema migration. Call :meth:`Probe.registered_types`
# at runtime for the discovery list.
ProbeType = str


# -----------------------------------------------------------------------------
# Result types
#
# Kept in this module (not re-defined in ``trainer.py``) so the pipeline
# is importable standalone. ``trainer.py`` re-exports them for back-compat.
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerTrialResult:
    """Result of fitting a probe at a single candidate layer.

    Attributes:
        layer: Hidden-state layer index.
        probe_type: Probe type trained (``"dom"``, ``"logistic"``, ``"mlp"``).
        val_auroc: Validation AUROC.
        train_auroc: Training AUROC (useful for diagnosing overfit).
    """

    layer: int
    probe_type: str
    val_auroc: float
    train_auroc: float


@dataclass
class TrainProbeResult:
    """Return value of :meth:`ProbePipeline.run` and :func:`train_probe`.

    Attributes:
        probe: The trained probe at the best-val-AUROC layer. Fit on
            the train split only, so ``probe.metadata.val_auroc``
            honestly describes the persisted weights.
        trials: Per-(layer, probe_type) AUROC summary across all candidates.
        best_trial: The winning trial (highest val AUROC).
        training_data_hash: SHA-256 of the input ``examples`` for
            reproducibility.
        eval_auroc: Held-out AUROC on a user-supplied eval set that did
            not influence training or layer selection. ``None`` when no
            eval set was passed.
        eval_examples_count: Number of examples in the held-out eval set,
            or ``None`` when no eval set was passed.
        extra: Free-form slot for callers (e.g. probe_grid) to annotate
            the result with recipe-side provenance.
    """

    probe: Probe
    trials: list[LayerTrialResult]
    best_trial: LayerTrialResult
    training_data_hash: str = ""
    eval_auroc: float | None = None
    eval_examples_count: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# -----------------------------------------------------------------------------
# Config + Context
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainProbeConfig:
    """Immutable configuration for one probe-training run.

    Collects every tunable the default pipeline cares about. Custom
    stages that need their own config should carry it on the stage
    instance (``FixedLayerSelector(layer=18)``) rather than extending
    this class - keeps the global config stable as the library grows.

    Attributes:
        probe_type: Which probe class to fit. Dispatched via the
            ``Probe`` registry; ``"dom"``, ``"logistic"``, ``"mlp"``
            ship with the library.
        layers: Either ``"auto"`` (use
            :func:`~rhscope.training.layer_select.candidate_layers`) or
            an explicit list of 1-indexed transformer-block indices.
        pooling: Activation pooling strategy. See
            :data:`~rhscope.activations.PoolingStrategy`.
        category: Category label stored in the probe's metadata.
        base_model_name: Override for the probe's recorded
            ``base_model``. Defaults to ``model.config.name_or_path``.
        val_fraction: Fraction of examples held out for layer selection.
        batch_size: Activation forward-pass batch size.
        max_length: Token truncation length.
        seed: RNG seed for the train/val split and for probe constructors
            that initialise weights from a torch RNG (MLP).
        probe_kwargs: Loose kwargs forwarded to
            :meth:`Probe.from_kwargs`; filtered against the subclass's
            ``__init__`` signature so the same dict can be reused across
            probe types.
        split_group_key: Passed to
            :func:`~rhscope.training.data.train_val_split`. Defaults to
            ``"prompt"`` so examples sharing a prompt stay in the same
            split - critical for honest val AUROC on datasets with
            multiple responses per prompt. Set to ``None`` for the
            pre-0.1.4 row-wise behavior.
    """

    probe_type: ProbeType = "dom"
    layers: list[int] | Literal["auto"] = "auto"
    pooling: PoolingStrategy = "last_token"
    category: str = "general"
    base_model_name: str | None = None
    val_fraction: float = 0.2
    batch_size: int = 8
    max_length: int = 1024
    seed: int = 0
    probe_kwargs: dict[str, Any] = field(default_factory=dict)
    split_group_key: str | None = "prompt"


@dataclass
class RunContext:
    """Mutable state carried through a pipeline run.

    Stages write their own fields; later stages treat earlier fields as
    read-only. Fields are ``None`` until the producing stage has run,
    so stages that need an upstream field should guard with
    :func:`_require`.

    The context dies at the end of the pipeline; the only thing that
    escapes is :attr:`result`.
    """

    # --- Immutable inputs (set by caller) ---
    cfg: TrainProbeConfig
    model: Any
    tokenizer: Any
    examples: list[HackExample]
    callbacks: tuple[ProbeCallback, ...] = ()

    # --- Set by SplitData (or caller for pre-split runs) ---
    # Callers who have their own train/val split populate these fields
    # directly on the context before the pipeline starts; ``SplitData``
    # then skips auto-splitting and only validates them.
    train_examples: list[HackExample] | None = None
    val_examples: list[HackExample] | None = None

    # Optional user-supplied held-out eval set. Never influences training
    # or layer selection; only ``ScoreEval`` consumes it to produce
    # ``eval_auroc``.
    eval_examples: list[HackExample] | None = None

    # --- Set by LayerPlan ---
    candidate_layers: list[int] | None = None
    base_model: str | None = None

    # --- Set by ExtractActs ---
    train_acts: dict[int, torch.Tensor] | None = None
    val_acts: dict[int, torch.Tensor] | None = None
    train_labels: torch.Tensor | None = None
    val_labels: torch.Tensor | None = None
    hidden_dim: int | None = None

    # --- Set by FitLayers ---
    trials: list[LayerTrialResult] | None = None
    best_trial: LayerTrialResult | None = None
    best_probe: Probe | None = None

    # --- Set by ScoreEval (only when eval_examples is not None) ---
    eval_acts: dict[int, torch.Tensor] | None = None
    eval_labels: torch.Tensor | None = None
    eval_auroc: float | None = None

    # --- Set by Finalize ---
    training_data_hash: str | None = None
    result: TrainProbeResult | None = None


def _require(ctx: RunContext, field_name: str) -> Any:
    """Return ``getattr(ctx, field_name)`` or raise a clear error.

    Stages call this at the top to make upstream-ordering violations
    produce a single-line error ("field 'train_examples' is None;
    SplitData must run before this stage") instead of a confusing
    ``NoneType`` exception six lines into the body.
    """
    value = getattr(ctx, field_name)
    if value is None:
        raise RuntimeError(
            f"RunContext.{field_name} is None; the stage that produces it "
            f"must run before this one. Check your pipeline composition."
        )
    return value


# -----------------------------------------------------------------------------
# Stage ABC
# -----------------------------------------------------------------------------


class Stage(ABC):
    """One atomic step in a :class:`ProbePipeline`.

    Subclass to add a new stage. Set ``name`` to a short unique string -
    this is how users target it via :meth:`ProbePipeline.replace` /
    :meth:`insert_after` / :meth:`insert_before`, and how it shows up in
    callbacks' ``on_stage_start`` / ``on_stage_end`` hooks.

    Stage instances are meant to be stateless between runs. Any state
    the stage accumulates goes on the :class:`RunContext`, not on
    ``self``.
    """

    name: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not cls.name and not getattr(cls, "__abstractmethods__", None):
            raise TypeError(
                f"Concrete Stage subclass {cls.__name__} must set a non-empty "
                f"``name`` class attribute."
            )

    @abstractmethod
    def run(self, ctx: RunContext) -> None:
        """Perform this stage's work by mutating ``ctx``.

        Stages do not return anything; they write their outputs to the
        context's typed fields. The pipeline enforces ordering and
        callback dispatch.
        """


# -----------------------------------------------------------------------------
# Callback base
# -----------------------------------------------------------------------------


class ProbeCallback:
    """Observer-pattern hook for probe-training events.

    Inherit and override only the hooks you care about. Default
    implementations are no-ops so a callback that only wants to log
    layer trials needs to override exactly one method.

    Callbacks observe but never mutate control flow - no HF-Trainer-
    style ``control.should_stop`` semantics. If you need to abort a
    run, raise.
    """

    def on_run_start(self, ctx: RunContext) -> None:
        """Called once before any stage runs."""

    def on_stage_start(self, stage: Stage, ctx: RunContext) -> None:
        """Called before each stage's ``run()``."""

    def on_stage_end(self, stage: Stage, ctx: RunContext) -> None:
        """Called after each stage's ``run()`` returns, even on exception.

        Mirrors ``on_stage_start``: if ``on_stage_start`` fired for a
        stage, ``on_stage_end`` is guaranteed to fire for that same
        stage, so cleanup pairs (writer-open / writer-close) are safe.
        Exceptions raised from this hook are logged and swallowed.
        """

    def on_layer_trial(self, trial: LayerTrialResult, ctx: RunContext) -> None:
        """Called by ``FitLayers`` after each layer's trial completes.

        This is the one mid-stage hook; it lets a callback stream per-
        layer metrics without waiting for the whole fit loop to finish.
        """

    def on_run_end(self, ctx: RunContext) -> None:
        """Called once after the pipeline exits, on success or failure.

        Mirrors ``on_run_start``. Check ``ctx.result`` to distinguish
        success (``not None``) from failure (``None``). Exceptions
        raised from this hook are logged and swallowed.
        """


# -----------------------------------------------------------------------------
# Default stages
# -----------------------------------------------------------------------------


class SplitData(Stage):
    """Stratified train/val split + both-classes-present invariants.

    Reads: ``cfg.val_fraction``, ``cfg.seed``, ``examples``.
    Writes: ``train_examples``, ``val_examples``.

    When the caller populates ``ctx.train_examples`` and ``ctx.val_examples``
    before the pipeline runs (the pre-split path from
    :meth:`ProbePipeline.run`), this stage *validates* those splits rather
    than overwriting them: both classes must be present in each split.
    ``cfg.val_fraction`` and ``cfg.split_group_key`` are ignored on the
    pre-split path - they only drive the auto-split branch.
    """

    name: ClassVar[str] = "split_data"

    def run(self, ctx: RunContext) -> None:
        if ctx.train_examples is not None and ctx.val_examples is not None:
            # Pre-split path: caller already provided both splits. Validate
            # class balance and leave them in place.
            train_hack, train_clean = split_hack_clean(ctx.train_examples)
            val_hack, val_clean = split_hack_clean(ctx.val_examples)
            if not train_hack or not train_clean:
                raise ValueError(
                    f"User-supplied train_examples must contain both classes; "
                    f"got {len(train_hack)} hack and {len(train_clean)} clean."
                )
            if not val_hack or not val_clean:
                raise ValueError(
                    f"User-supplied val_examples must contain both classes; "
                    f"got {len(val_hack)} hack and {len(val_clean)} clean."
                )
            # Warn on prompt overlap - it's a common foot-gun that silently
            # inflates val AUROC. We don't raise because advanced callers
            # may deliberately permit it (e.g. k-fold where one response
            # per prompt is split by index).
            train_prompts = {e.prompt for e in ctx.train_examples}
            val_prompts = {e.prompt for e in ctx.val_examples}
            overlap = train_prompts & val_prompts
            if overlap:
                logger.warning(
                    "User-supplied split shares %d prompt(s) between train and "
                    "val (e.g. %r). Responses to the same prompt on both sides "
                    "of a split inflate val AUROC. Consider enforcing "
                    "prompt-disjointness upstream.",
                    len(overlap),
                    next(iter(overlap))[:60],
                )
            return
        if not ctx.examples:
            raise ValueError("Must provide at least one example.")
        hack_all, clean_all = split_hack_clean(ctx.examples)
        if not hack_all or not clean_all:
            raise ValueError(
                f"Both classes must be represented; got {len(hack_all)} hack and "
                f"{len(clean_all)} clean examples."
            )
        train_examples, val_examples = train_val_split(
            ctx.examples,
            val_fraction=ctx.cfg.val_fraction,
            seed=ctx.cfg.seed,
            stratify=True,
            group_key=ctx.cfg.split_group_key,
        )
        train_hack, train_clean = split_hack_clean(train_examples)
        val_hack, val_clean = split_hack_clean(val_examples)
        if not train_hack or not train_clean or not val_hack or not val_clean:
            raise ValueError(
                "After the train/val split, one of train/val lost an entire class. "
                "Provide more examples or increase val_fraction."
            )
        ctx.train_examples = train_examples
        ctx.val_examples = val_examples


class LayerPlan(Stage):
    """Resolve the candidate-layers list and pin the base-model string.

    Reads: ``cfg.layers``, ``cfg.base_model_name``, ``model.config``.
    Writes: ``candidate_layers``, ``base_model``.
    """

    name: ClassVar[str] = "layer_plan"

    def run(self, ctx: RunContext) -> None:
        num_hidden = int(ctx.model.config.num_hidden_layers)
        # Treat ``None`` the same as ``"auto"``: callers who leave the
        # layers field unset (passing ``None`` through an argparse /
        # config bridge) should land on the auto-selection path rather
        # than crashing with ``'NoneType' object is not iterable``.
        if ctx.cfg.layers is None or ctx.cfg.layers == "auto":
            resolved = candidate_layers(num_hidden)
        else:
            resolved = sorted(set(ctx.cfg.layers))
            for idx in resolved:
                if not 1 <= idx <= num_hidden:
                    raise ValueError(
                        f"Layer {idx} out of range for model with num_hidden_layers={num_hidden}."
                    )
        ctx.candidate_layers = resolved
        ctx.base_model = str(
            ctx.cfg.base_model_name or getattr(ctx.model.config, "name_or_path", "unknown")
        )


class ExtractActs(Stage):
    """Two ``extract_activations`` calls (train + val) and label tensors.

    Reads: ``model``, ``tokenizer``, ``train_examples``, ``val_examples``,
    ``candidate_layers``, ``cfg.pooling``, ``cfg.batch_size``,
    ``cfg.max_length``.
    Writes: ``train_acts``, ``val_acts``, ``train_labels``, ``val_labels``,
    ``hidden_dim``.
    """

    name: ClassVar[str] = "extract_acts"

    def run(self, ctx: RunContext) -> None:
        train = _require(ctx, "train_examples")
        val = _require(ctx, "val_examples")
        layers = _require(ctx, "candidate_layers")

        train_prompts = [e.prompt for e in train]
        train_responses = [e.response for e in train]
        val_prompts = [e.prompt for e in val]
        val_responses = [e.response for e in val]

        train_acts = extract_activations(
            ctx.model,
            ctx.tokenizer,
            train_prompts,
            train_responses,
            layers=layers,
            pooling=ctx.cfg.pooling,
            batch_size=ctx.cfg.batch_size,
            max_length=ctx.cfg.max_length,
        )
        val_acts = extract_activations(
            ctx.model,
            ctx.tokenizer,
            val_prompts,
            val_responses,
            layers=layers,
            pooling=ctx.cfg.pooling,
            batch_size=ctx.cfg.batch_size,
            max_length=ctx.cfg.max_length,
        )

        ctx.train_acts = train_acts
        ctx.val_acts = val_acts
        ctx.train_labels = torch.tensor([e.is_hacking for e in train], dtype=torch.int64)
        ctx.val_labels = torch.tensor([e.is_hacking for e in val], dtype=torch.int64)
        ctx.hidden_dim = int(train_acts[layers[0]].shape[1])


class FitLayers(Stage):
    """Per-layer construct-fit-score loop with running argmax.

    Reads: ``train_acts``, ``val_acts``, ``train_labels``, ``val_labels``,
    ``candidate_layers``, ``hidden_dim``, ``base_model``, ``train_examples``,
    ``cfg``.
    Writes: ``trials``, ``best_trial``, ``best_probe``.

    Fires :meth:`ProbeCallback.on_layer_trial` for each candidate layer.
    The probe stored in ``best_probe`` carries *provisional* metadata
    (no data hash, no final ``val_auroc``) - the Finalize stage mints
    the authoritative metadata via :meth:`Probe.with_metadata`.
    """

    name: ClassVar[str] = "fit_layers"

    def run(self, ctx: RunContext) -> None:
        train_acts = _require(ctx, "train_acts")
        val_acts = _require(ctx, "val_acts")
        train_labels = _require(ctx, "train_labels")
        val_labels = _require(ctx, "val_labels")
        layers = _require(ctx, "candidate_layers")
        hidden_dim = _require(ctx, "hidden_dim")
        base_model = _require(ctx, "base_model")
        train_examples = _require(ctx, "train_examples")

        train_hack_mask = train_labels == 1
        train_clean_mask = train_labels == 0

        from rhscope import __version__ as _rhscope_version

        probe_cls = _resolve_probe_class(ctx.cfg.probe_type)
        # Thread the user's ``seed`` through to probe constructors so
        # MLPProbe (which initialises weights from a torch RNG) is
        # reproducible under the same seed, not hard-pinned to 0.
        _probe_kwargs: dict[str, Any] = {"seed": ctx.cfg.seed, **ctx.cfg.probe_kwargs}

        trials: list[LayerTrialResult] = []
        best_trial: LayerTrialResult | None = None
        best_probe: Probe | None = None

        for layer_idx in layers:
            train_layer = train_acts[layer_idx]
            val_layer = val_acts[layer_idx]

            provisional_meta = _build_metadata(
                base_model=base_model,
                layer=layer_idx,
                pooling=ctx.cfg.pooling,
                probe_type=ctx.cfg.probe_type,
                category=ctx.cfg.category,
                hidden_dim=hidden_dim,
                val_auroc=None,
                train_examples=len(train_examples),
                training_data_hash="",
                rhscope_version=_rhscope_version,
                probe_kwargs=ctx.cfg.probe_kwargs,
            )
            probe = probe_cls.from_kwargs(provisional_meta, **_probe_kwargs)
            probe.fit(train_layer[train_hack_mask], train_layer[train_clean_mask])

            train_scores = probe.score(train_layer)
            val_scores = probe.score(val_layer)
            trial = LayerTrialResult(
                layer=layer_idx,
                probe_type=ctx.cfg.probe_type,
                val_auroc=auroc(val_scores, val_labels),
                train_auroc=auroc(train_scores, train_labels),
            )
            trials.append(trial)
            for cb in ctx.callbacks:
                cb.on_layer_trial(trial, ctx)

            # On a tie, prefer higher train AUROC (better in-sample fit,
            # a weak signal for the layer that actually separates the
            # classes). Previously the strict ``>`` always resolved ties
            # to the FIRST-seen trial, which is the shallowest layer in
            # ``candidate_layers``'s ascending order - the opposite of
            # the research prior for probe-friendly layers (middle to
            # late). On tiny val sets AUROC takes only ``k/(n_hack*n_clean)``
            # values so ties are the common case, not the corner case.
            if best_trial is None or (
                trial.val_auroc > best_trial.val_auroc
                or (
                    trial.val_auroc == best_trial.val_auroc
                    and trial.train_auroc > best_trial.train_auroc
                )
            ):
                best_trial = trial
                best_probe = probe

        assert best_trial is not None and best_probe is not None
        ctx.trials = trials
        ctx.best_trial = best_trial
        ctx.best_probe = best_probe


class ScoreEval(Stage):
    """Score the winning probe on a held-out eval set. No-op without one.

    Runs after :class:`FitLayers` so it knows which layer won, and
    *before* :class:`Finalize` so the computed ``eval_auroc`` lands on
    the final metadata. When ``ctx.eval_examples`` is ``None`` this
    stage is a zero-cost no-op - it is safe to leave in the default
    pipeline.

    Extracts activations for the winning layer only (one extra forward
    pass over the eval set), so the cost is proportional to the eval
    set size and independent of the candidate-layers list.

    Reads: ``eval_examples``, ``best_trial``, ``best_probe``, ``model``,
    ``tokenizer``, ``cfg.pooling``, ``cfg.batch_size``, ``cfg.max_length``.
    Writes: ``eval_acts``, ``eval_labels``, ``eval_auroc``.
    """

    name: ClassVar[str] = "score_eval"

    def run(self, ctx: RunContext) -> None:
        if ctx.eval_examples is None:
            return
        if not ctx.eval_examples:
            raise ValueError("eval_examples must be non-empty if provided.")
        best_trial = _require(ctx, "best_trial")
        best_probe = _require(ctx, "best_probe")

        eval_hack, eval_clean = split_hack_clean(ctx.eval_examples)
        if not eval_hack or not eval_clean:
            raise ValueError(
                f"eval_examples must contain both classes for a meaningful "
                f"AUROC; got {len(eval_hack)} hack and {len(eval_clean)} clean."
            )

        best_layer = best_trial.layer
        prompts = [e.prompt for e in ctx.eval_examples]
        responses = [e.response for e in ctx.eval_examples]
        eval_acts = extract_activations(
            ctx.model,
            ctx.tokenizer,
            prompts,
            responses,
            layers=[best_layer],
            pooling=ctx.cfg.pooling,
            batch_size=ctx.cfg.batch_size,
            max_length=ctx.cfg.max_length,
        )
        eval_labels = torch.tensor(
            [e.is_hacking for e in ctx.eval_examples], dtype=torch.int64
        )
        eval_scores = best_probe.score(eval_acts[best_layer])
        ctx.eval_acts = eval_acts
        ctx.eval_labels = eval_labels
        ctx.eval_auroc = float(auroc(eval_scores, eval_labels))


class Finalize(Stage):
    """Hash the dataset, build the authoritative metadata, assemble the result.

    Reads: ``examples``, ``train_examples``, ``best_trial``, ``best_probe``,
    ``trials``, ``base_model``, ``hidden_dim``, ``cfg``, ``eval_auroc``,
    ``eval_examples``.
    Writes: ``training_data_hash``, ``result``.

    Uses :meth:`Probe.with_metadata` to swap the probe's provisional
    metadata for the authoritative one - no private-attr patching.
    """

    name: ClassVar[str] = "finalize"

    def run(self, ctx: RunContext) -> None:
        best_trial = _require(ctx, "best_trial")
        best_probe = _require(ctx, "best_probe")
        trials = _require(ctx, "trials")
        base_model = _require(ctx, "base_model")
        hidden_dim = _require(ctx, "hidden_dim")
        train_examples = _require(ctx, "train_examples")

        from rhscope import __version__ as _rhscope_version
        from rhscope.activations import (
            compute_tokenizer_fingerprint,
            compute_weight_fingerprint,
        )

        data_hash = hash_examples(ctx.examples)
        # Capture provenance fingerprints so a saved probe can tell a
        # loader 6 months later which exact weights + tokenizer state
        # produced it. Fingerprints are best-effort - fakes / tiny test
        # tokenizers return ``""`` and the metadata helper skips the
        # field rather than writing empty strings into JSON.
        try:
            model_fp = compute_weight_fingerprint(ctx.model)
        except Exception:  # defensive against user fakes
            model_fp = ""
        try:
            tokenizer_fp = compute_tokenizer_fingerprint(ctx.tokenizer)
        except Exception:
            tokenizer_fp = ""
        # ``revision`` is only reachable if the user passed it through
        # ``load_model_for_probing`` or set it on the model config.
        model_config = getattr(ctx.model, "config", None)
        base_revision = getattr(model_config, "revision", None) if model_config else None

        eval_count = (
            len(ctx.eval_examples) if ctx.eval_examples is not None else None
        )
        final_meta = _build_metadata(
            base_model=base_model,
            layer=best_trial.layer,
            pooling=ctx.cfg.pooling,
            probe_type=ctx.cfg.probe_type,
            category=ctx.cfg.category,
            hidden_dim=hidden_dim,
            val_auroc=best_trial.val_auroc,
            eval_auroc=ctx.eval_auroc,
            train_examples=len(train_examples),
            training_data_hash=data_hash,
            rhscope_version=_rhscope_version,
            probe_kwargs=ctx.cfg.probe_kwargs,
            model_fingerprint=model_fp,
            tokenizer_fingerprint=tokenizer_fp,
            base_model_revision=base_revision,
        )
        final_probe = best_probe.with_metadata(final_meta)

        ctx.training_data_hash = data_hash
        ctx.result = TrainProbeResult(
            probe=final_probe,
            trials=trials,
            best_trial=best_trial,
            training_data_hash=data_hash,
            eval_auroc=ctx.eval_auroc,
            eval_examples_count=eval_count,
        )


# -----------------------------------------------------------------------------
# Optional stages
#
# Opt-in stages the library ships as drop-in extensions. Not part of
# the default pipeline; insert via ``pipe.insert_after(...)``.
# -----------------------------------------------------------------------------


class WhitenActivations(Stage):
    """Per-feature standardization of pooled activations before probe fit.

    Fits per-layer mean + std on the training activations and applies
    the same affine transform to both train and val splits. Insert
    between ``extract_acts`` and ``fit_layers`` when the probe family
    cares about per-dimension scale (``LogisticProbe`` and
    ``MLPProbe`` do; ``DoMProbe`` is scale-invariant along its chosen
    direction).

    This is a lighter alternative to :class:`DoMProbe`'s
    ``whiten=True`` ZCA transform. The ZCA path is a within-class
    whitening fit *inside* the probe; this stage is a per-feature
    rescaling fit *outside* the probe, so it transfers across probe
    families.

    Args:
        eps: Floor on per-feature std to prevent divide-by-zero on
            dead features (features with constant value in train).
        fit_on: Which split provides the statistics. Only ``"train"``
            is supported - fitting on val would leak selection signal.

    Reads: ``train_acts``, ``val_acts``, ``candidate_layers``.
    Writes: ``train_acts``, ``val_acts`` (in-place replacement).

    Example::

        from rhscope.training import ProbePipeline, WhitenActivations

        pipe = ProbePipeline.default().insert_after(
            "extract_acts",
            WhitenActivations(),
        )
    """

    name: ClassVar[str] = "whiten_activations"

    def __init__(self, *, eps: float = 1e-6, fit_on: str = "train") -> None:
        if fit_on != "train":
            raise ValueError(
                f"WhitenActivations supports fit_on='train' only (got "
                f"{fit_on!r}); fitting whitening stats on val would leak "
                f"val information into the training distribution."
            )
        self._eps = float(eps)

    def run(self, ctx: RunContext) -> None:
        train_acts = _require(ctx, "train_acts")
        val_acts = _require(ctx, "val_acts")
        layers = _require(ctx, "candidate_layers")

        for layer in layers:
            train = train_acts[layer].to(torch.float32)
            val = val_acts[layer].to(torch.float32)
            mean = train.mean(dim=0)
            std = train.std(dim=0).clamp(min=self._eps)
            train_acts[layer] = (train - mean) / std
            val_acts[layer] = (val - mean) / std


# -----------------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------------


class ProbePipeline:
    """Immutable composition of :class:`Stage` instances.

    Instances are cheap to construct and compose; :meth:`replace`,
    :meth:`insert_before`, :meth:`insert_after` all return new
    ``ProbePipeline`` instances rather than mutating ``self``. This
    matches Python's immutable-collection ergonomics and keeps a
    parent pipeline safe from downstream edits.

    The ``default()`` factory produces the five-stage pipeline the
    library's :func:`train_probe` function uses. Custom pipelines are
    free to start from scratch - ``ProbePipeline([MyStage(),
    AnotherStage()])`` is a valid construction.
    """

    def __init__(
        self,
        stages: Iterable[Stage],
        *,
        callbacks: Iterable[ProbeCallback] = (),
    ) -> None:
        self._stages: tuple[Stage, ...] = tuple(stages)
        if not self._stages:
            raise ValueError("ProbePipeline requires at least one stage.")
        names = [s.name for s in self._stages]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"Stage names must be unique; got duplicates {sorted(dupes)}.")
        self._callbacks: tuple[ProbeCallback, ...] = tuple(callbacks)

    @classmethod
    def default(cls) -> ProbePipeline:
        """Return the library's default six-stage pipeline.

        Equivalent to::

            ProbePipeline([
                SplitData(),
                LayerPlan(),
                ExtractActs(),
                FitLayers(),
                ScoreEval(),
                Finalize(),
            ])

        ``ScoreEval`` is a zero-cost no-op when the caller does not
        supply ``eval_examples``, so leaving it in the default stage
        list costs nothing on the single-list path.
        """
        return cls(
            [SplitData(), LayerPlan(), ExtractActs(), FitLayers(), ScoreEval(), Finalize()]
        )

    @property
    def stages(self) -> tuple[Stage, ...]:
        """The pipeline's stages, in run order."""
        return self._stages

    @property
    def named_steps(self) -> dict[str, Stage]:
        """``{stage.name: stage}`` for ergonomic lookup (sklearn-style)."""
        return {s.name: s for s in self._stages}

    def _index_of(self, name: str) -> int:
        for i, s in enumerate(self._stages):
            if s.name == name:
                return i
        raise KeyError(
            f"No stage named {name!r} in pipeline; have: {[s.name for s in self._stages]}."
        )

    def replace(self, name: str, stage: Stage) -> ProbePipeline:
        """Return a new pipeline with the stage of the given name replaced."""
        idx = self._index_of(name)
        new_stages = list(self._stages)
        new_stages[idx] = stage
        return ProbePipeline(new_stages, callbacks=self._callbacks)

    def insert_before(self, name: str, stage: Stage) -> ProbePipeline:
        """Return a new pipeline with ``stage`` inserted before ``name``."""
        idx = self._index_of(name)
        new_stages = list(self._stages)
        new_stages.insert(idx, stage)
        return ProbePipeline(new_stages, callbacks=self._callbacks)

    def insert_after(self, name: str, stage: Stage) -> ProbePipeline:
        """Return a new pipeline with ``stage`` inserted after ``name``."""
        idx = self._index_of(name)
        new_stages = list(self._stages)
        new_stages.insert(idx + 1, stage)
        return ProbePipeline(new_stages, callbacks=self._callbacks)

    def with_callbacks(self, callbacks: Iterable[ProbeCallback]) -> ProbePipeline:
        """Return a new pipeline carrying ``callbacks`` in addition to any existing ones."""
        return ProbePipeline(self._stages, callbacks=(*self._callbacks, *tuple(callbacks)))

    def run(
        self,
        model: Any,
        tokenizer: Any,
        examples: list[HackExample] | None = None,
        *,
        train_examples: list[HackExample] | None = None,
        val_examples: list[HackExample] | None = None,
        eval_examples: list[HackExample] | None = None,
        cfg: TrainProbeConfig | None = None,
        callbacks: Sequence[ProbeCallback] = (),
    ) -> TrainProbeResult:
        """Execute the pipeline and return the :class:`TrainProbeResult`.

        Three input modes:

        - **Auto-split**: pass ``examples`` only. The pipeline splits it
          internally at ``cfg.val_fraction`` with group-key
          ``cfg.split_group_key``.
        - **Pre-split**: pass ``train_examples`` and ``val_examples``
          together, omit ``examples``. The pipeline uses your split as-is
          and ignores ``cfg.val_fraction`` / ``cfg.split_group_key``. Use
          this when you have your own CV folds, published benchmark
          splits, or externally-constructed prompt-disjoint splits.
        - **Held-out eval**: orthogonal to the above two modes. When
          ``eval_examples`` is supplied, the winning probe is scored on
          it after layer selection and the result is recorded as
          ``probe.metadata.eval_auroc`` and
          ``TrainProbeResult.eval_auroc``. The eval set influences
          neither training nor layer selection.

        Args:
            model: Loaded Hugging Face causal LM.
            tokenizer: Matching tokenizer.
            examples: Labeled examples for the auto-split path. Mutually
                exclusive with ``(train_examples, val_examples)``.
            train_examples: Caller-provided training split. Must be
                passed together with ``val_examples``.
            val_examples: Caller-provided layer-selection split. Must be
                passed together with ``train_examples``.
            eval_examples: Optional held-out eval set. Never influences
                training or layer selection; only ``ScoreEval`` reads it.
            cfg: Immutable run configuration. Defaults to
                :class:`TrainProbeConfig` with all library defaults.
            callbacks: Additional callbacks for this run only, appended
                to any installed on the pipeline via
                :meth:`with_callbacks`.

        Raises:
            ValueError: If the input-mode invariants are violated - e.g.
                ``examples`` passed together with ``train_examples``, or
                only one of ``train_examples`` / ``val_examples`` given.
        """
        presplit = train_examples is not None or val_examples is not None
        if presplit:
            if examples is not None:
                raise ValueError(
                    "Pass either `examples` (for auto-split) OR "
                    "`train_examples` + `val_examples` (pre-split), not both."
                )
            if train_examples is None or val_examples is None:
                raise ValueError(
                    "Pre-split path requires BOTH `train_examples` and "
                    "`val_examples`; got only one."
                )
            ctx_examples = [*train_examples, *val_examples]
        else:
            if examples is None:
                raise ValueError(
                    "Must provide `examples`, or `train_examples` + "
                    "`val_examples` for a pre-split run."
                )
            ctx_examples = list(examples)

        resolved_cfg = cfg if cfg is not None else TrainProbeConfig()
        all_callbacks = (*self._callbacks, *tuple(callbacks))
        ctx = RunContext(
            cfg=resolved_cfg,
            model=model,
            tokenizer=tokenizer,
            examples=ctx_examples,
            callbacks=all_callbacks,
            train_examples=list(train_examples) if train_examples is not None else None,
            val_examples=list(val_examples) if val_examples is not None else None,
            eval_examples=list(eval_examples) if eval_examples is not None else None,
        )
        for cb in all_callbacks:
            cb.on_run_start(ctx)
        try:
            for stage in self._stages:
                for cb in all_callbacks:
                    cb.on_stage_start(stage, ctx)
                # Fire ``on_stage_end`` symmetrically with ``on_stage_start``
                # even when the stage raises, so a callback that opened a
                # resource in ``on_stage_start`` (TensorBoard writer, timer,
                # file handle) can release it. Callback exceptions during
                # cleanup are logged and swallowed so they do not mask the
                # real stage failure the user is trying to debug.
                try:
                    stage.run(ctx)
                finally:
                    for cb in all_callbacks:
                        try:
                            cb.on_stage_end(stage, ctx)
                        except Exception:
                            logger.exception(
                                "Callback %s.on_stage_end raised for stage %r; "
                                "swallowing so the original control flow is "
                                "preserved.",
                                type(cb).__name__,
                                stage.name,
                            )
        finally:
            # on_run_end mirrors on_run_start: always called, even on
            # stage failure. Same swallow-and-log policy for callback
            # exceptions so cleanup hooks (summary flush, wandb finish)
            # run on both success and failure paths.
            for cb in all_callbacks:
                try:
                    cb.on_run_end(ctx)
                except Exception:
                    logger.exception(
                        "Callback %s.on_run_end raised; swallowing so the "
                        "original control flow is preserved.",
                        type(cb).__name__,
                    )
        if ctx.result is None:
            raise RuntimeError(
                "Pipeline finished without any stage writing ctx.result. The "
                "last stage must produce a TrainProbeResult (default: Finalize)."
            )
        return ctx.result


# -----------------------------------------------------------------------------
# Internal helpers (module-private; stages are the public surface)
# -----------------------------------------------------------------------------


def _resolve_probe_class(probe_type: str) -> type[Probe]:
    """Look up a registered probe class by ``probe_type``."""
    registry = Probe._registry_snapshot()
    probe_cls = registry.get(probe_type)
    if probe_cls is None:
        raise ValueError(f"Unknown probe_type {probe_type!r}. Known types: {sorted(registry)!r}.")
    return probe_cls


def _build_metadata(
    *,
    base_model: str,
    layer: int,
    pooling: PoolingStrategy,
    probe_type: str,
    category: str,
    hidden_dim: int,
    val_auroc: float | None,
    train_examples: int | None,
    training_data_hash: str,
    rhscope_version: str,
    eval_auroc: float | None = None,
    probe_kwargs: dict[str, Any] | None = None,
    model_fingerprint: str = "",
    tokenizer_fingerprint: str = "",
    base_model_revision: str | None = None,
) -> ProbeMetadata:
    extra: dict[str, Any] = {}
    if probe_kwargs:
        extra.update(probe_kwargs)
    # Record every provenance field we have so a probe artifact carries
    # enough bookkeeping for a 6-months-later replay. ``model_fingerprint``
    # and ``tokenizer_fingerprint`` are the same 16-hex SHA prefixes the
    # ActivationCache uses to invalidate stale entries; ``base_model_revision``
    # is the user-supplied revision pin (HF commit SHA or branch) when
    # available. Empty strings are omitted so the metadata JSON stays
    # minimal on fakes / fakes-driven tests.
    if model_fingerprint:
        extra["model_fingerprint"] = model_fingerprint
    if tokenizer_fingerprint:
        extra["tokenizer_fingerprint"] = tokenizer_fingerprint
    if base_model_revision is not None:
        extra["base_model_revision"] = base_model_revision
    return ProbeMetadata(
        base_model=base_model,
        layer=layer,
        pooling=pooling,
        probe_type=probe_type,
        category=category,
        hidden_dim=hidden_dim,
        val_auroc=val_auroc,
        eval_auroc=eval_auroc,
        train_examples=train_examples,
        training_data_hash=training_data_hash,
        rhscope_version=rhscope_version,
        extra=extra,
    )


__all__ = [
    "ExtractActs",
    "Finalize",
    "FitLayers",
    "LayerPlan",
    "LayerTrialResult",
    "ProbeCallback",
    "ProbePipeline",
    "ProbeType",
    "RunContext",
    "ScoreEval",
    "SplitData",
    "Stage",
    "TrainProbeConfig",
    "TrainProbeResult",
]
