"""Composable probe-training pipeline - framework pieces.

The procedural :func:`train_probe` function wraps a fixed sequence of
stages: validate + split the data, resolve candidate layers, extract
activations, fit a probe per layer, select the best by val AUROC, and
finalise the metadata. Those stages have always been there - they just
lived inline in one 200-line function with no seams between them.

This package exposes the composition framework (``Stage`` ABC,
``ProbePipeline``, ``RunContext``, ``ProbeCallback``, config + result
dataclasses). Concrete stage implementations live in
:mod:`rhscope.training.stages`, one file per stage - the code a user
would copy to write their own.

The design is sklearn-flavoured:

- Each stage is a small class with a ``name`` and a ``run(ctx)`` method.
- The pipeline carries a tuple of stages and runs them in order.
- Users extend by **composition**, not inheritance:

  .. code-block:: python

      from rhscope.training import ProbePipeline, WhitenActivations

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
   the ``FitLayers`` stage dispatches via :meth:`Probe.get_class` and
   needs no edit.
2. **Insert feature preprocessing** -
   ``pipe.insert_after("extract_acts", WhitenActivations(...))``.
3. **Replace layer selection** -
   ``pipe.replace("fit_layers", FixedLayerSelector(layer=18))`` or
   write a custom :class:`Stage` subclass under
   :mod:`rhscope.training.stages`.

Module layout:

    :mod:`.types`  - ``TrainProbeConfig``, ``TrainProbeResult``,
                     ``LayerTrialResult``, ``ProbeType``.
    :mod:`.core`   - ``Stage`` ABC, ``RunContext``, ``ProbeCallback``,
                     ``ProbePipeline``.
"""

from __future__ import annotations

# Side-effect imports: register probe subclasses before FitLayers dispatches via the registry.
from rhscope.probes.dom import DoMProbe  # noqa: F401 - registration side-effect
from rhscope.probes.logistic import LogisticProbe  # noqa: F401 - registration side-effect
from rhscope.probes.mlp import MLPProbe  # noqa: F401 - registration side-effect
from rhscope.probes.online import OnlineProbe  # noqa: F401 - registration side-effect
from rhscope.training.pipeline.core import (
    ProbeCallback,
    ProbePipeline,
    RunContext,
    Stage,
)
from rhscope.training.pipeline.types import (
    LayerTrialResult,
    ProbeType,
    TrainProbeConfig,
    TrainProbeResult,
)

__all__ = [
    "LayerTrialResult",
    "ProbeCallback",
    "ProbePipeline",
    "ProbeType",
    "RunContext",
    "Stage",
    "TrainProbeConfig",
    "TrainProbeResult",
]
