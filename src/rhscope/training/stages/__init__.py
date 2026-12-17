"""Built-in :class:`~rhscope.training.pipeline.Stage` implementations.

The default :meth:`ProbePipeline.default()
<rhscope.training.pipeline.ProbePipeline.default>` composes the six
stages in this package, in this order:

    1. :class:`SplitData`      - stratified train/val split (or validate a
                                 caller-supplied split).
    2. :class:`LayerPlan`      - resolve ``cfg.layers="auto"`` to concrete
                                 transformer-block indices.
    3. :class:`ExtractActs`    - two forward passes (train + val) over the
                                 candidate layers.
    4. :class:`FitLayers`      - construct / fit / score a probe per layer,
                                 running-argmax by val AUROC.
    5. :class:`ScoreEval`      - optional held-out eval scoring (no-op when
                                 the caller does not supply ``eval_examples``).
    6. :class:`Finalize`       - hash the dataset, mint the authoritative
                                 metadata, assemble :class:`TrainProbeResult`.

Plus one optional stage shipped here for convenience:

    - :class:`WhitenActivations`  - per-feature standardization
                                    (not in the default pipeline;
                                    ``pipe.insert_after("extract_acts", ...)``).

**Writing your own stage** - one file per stage, same shape as
:mod:`rhscope.training.stages.split_data`. Minimal template::

    from typing import ClassVar
    from rhscope.training.stages import RunContext, Stage

    class MyStage(Stage):
        name: ClassVar[str] = "my_stage"

        def run(self, ctx: RunContext) -> None:
            train_acts = ctx.train_acts  # read prior-stage outputs off ctx
            # ... do work, write results back to ``ctx`` ...

Then compose it via :meth:`ProbePipeline.insert_after
<rhscope.training.pipeline.ProbePipeline.insert_after>` /
:meth:`replace <rhscope.training.pipeline.ProbePipeline.replace>` /
:meth:`insert_before <rhscope.training.pipeline.ProbePipeline.insert_before>`.
"""

from __future__ import annotations

from rhscope.training.pipeline import RunContext, Stage
from rhscope.training.stages.extract_acts import ExtractActs
from rhscope.training.stages.finalize import Finalize
from rhscope.training.stages.fit_layers import FitLayers
from rhscope.training.stages.layer_plan import LayerPlan
from rhscope.training.stages.score_eval import ScoreEval
from rhscope.training.stages.split_data import SplitData
from rhscope.training.stages.whiten import WhitenActivations

__all__ = [
    "ExtractActs",
    "Finalize",
    "FitLayers",
    "LayerPlan",
    "RunContext",
    "ScoreEval",
    "SplitData",
    "Stage",
    "WhitenActivations",
]
