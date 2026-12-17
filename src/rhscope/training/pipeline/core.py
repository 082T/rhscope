"""Framework pieces of the probe-training pipeline.

``Stage`` ABC, ``RunContext`` dataclass, ``ProbeCallback`` observer, and
``ProbePipeline``. The dataclass inputs/outputs live in
:mod:`rhscope.training.pipeline.types`; concrete stages live in
:mod:`rhscope.training.stages`.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from rhscope.probes.base import Probe
from rhscope.training.data import HackExample
from rhscope.training.pipeline.types import (
    LayerTrialResult,
    TrainProbeConfig,
    TrainProbeResult,
)

logger = logging.getLogger(__name__)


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

    See :mod:`rhscope.training.stages` for the shipped stages (one file
    per stage - copy any of them as a template for your own).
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
# RunContext
# -----------------------------------------------------------------------------


@dataclass
class RunContext:
    """Mutable state carried through a pipeline run.

    Stages write their own fields; later stages treat earlier fields as
    read-only. Fields are ``None`` until the producing stage has run,
    so stages that need an upstream field call :meth:`require` at the
    top of ``run``.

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

    def require(self, field_name: str) -> Any:
        """Return ``getattr(self, field_name)`` or raise a clear error.

        Stages call this at the top to make upstream-ordering violations
        produce a single-line error ("field 'train_examples' is None;
        SplitData must run before this stage") instead of a confusing
        ``NoneType`` exception six lines into the body.
        """
        value = getattr(self, field_name)
        if value is None:
            raise RuntimeError(
                f"RunContext.{field_name} is None; the stage that produces it "
                f"must run before this one. Check your pipeline composition."
            )
        return value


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

    The ``default()`` factory produces the six-stage pipeline the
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
        # Imported here (not at module top) so pipeline stays a leaf in
        # the training package import graph: stages depend on pipeline
        # for ``Stage``/``RunContext``, pipeline does not depend on
        # stages.
        from rhscope.training.stages import (
            ExtractActs,
            Finalize,
            FitLayers,
            LayerPlan,
            ScoreEval,
            SplitData,
        )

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
