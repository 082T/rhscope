"""Dataclass inputs and outputs for :class:`ProbePipeline`.

Kept separate from the framework code (``Stage`` ABC, pipeline,
callbacks) so a reader can see the full I/O surface of a run in one
place. All dataclasses here are POD-ish: no methods beyond
``__post_init__``-style validation, no dependencies on the stage
machinery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rhscope.activations import PoolingStrategy
from rhscope.probes.base import Probe

# ``probe_type`` is the registry discriminator, resolved at runtime via
# :meth:`Probe.get_class`. We alias ``str`` here rather than a
# ``Literal`` of the shipped built-ins so that user-registered probe
# subclasses (``class MyProbe(Probe): probe_type = "my_probe"``) typecheck
# through ``train_probe(probe_type=...)`` and ``TrainProbeConfig`` without
# requiring a core-schema migration. Call :meth:`Probe.registered_types`
# at runtime for the discovery list.
ProbeType = str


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
        cache_dir: If set, activations extracted during the run are
            keyed through an :class:`~rhscope.activations.ActivationCache`
            at this directory. The biggest win is a probe-grid sweep
            that trains many probes over the same ``(model, examples)``
            pair: the first run pays the forward-pass cost, every
            subsequent run is served from disk. Entries are keyed on
            the model's weight fingerprint and the tokenizer's surface
            identity, so LoRA / tokenizer changes do not serve stale
            activations.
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
    cache_dir: str | Path | None = None
