"""Probe training orchestration.

The public entry point is ``rhscope.training.trainer.train_probe``. Supporting
modules handle data loading and layer-candidate selection.
"""

from __future__ import annotations

from rhscope.training.data import HackExample, load_hack_examples, split_hack_clean
from rhscope.training.layer_select import candidate_layers
from rhscope.training.trainer import LayerTrialResult, TrainProbeResult, train_probe

__all__ = [
    "HackExample",
    "LayerTrialResult",
    "TrainProbeResult",
    "candidate_layers",
    "load_hack_examples",
    "split_hack_clean",
    "train_probe",
]
