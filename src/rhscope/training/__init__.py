"""Probe training orchestration.

The public entry point is ``rhscope.training.trainer.train_probe``. Supporting
modules handle data loading and layer-candidate selection.
"""

from __future__ import annotations

from rhscope.training.data import HackExample, load_hack_examples, split_hack_clean
from rhscope.training.layer_select import candidate_layers
from rhscope.training.pipeline import (
    LayerTrialResult,
    ProbeCallback,
    ProbePipeline,
    ProbeType,
    RunContext,
    Stage,
    TrainProbeConfig,
    TrainProbeResult,
)
from rhscope.training.stages import (
    ExtractActs,
    Finalize,
    FitLayers,
    LayerPlan,
    ScoreEval,
    SplitData,
    WhitenActivations,
)
from rhscope.training.trainer import load_model_for_probing, train_probe

__all__ = [
    "ExtractActs",
    "Finalize",
    "FitLayers",
    "HackExample",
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
    "WhitenActivations",
    "candidate_layers",
    "load_hack_examples",
    "load_model_for_probing",
    "split_hack_clean",
    "train_probe",
]
