"""Reproducible training recipes.

A *recipe* is a declarative, model-agnostic specification of a post-training
run:

    - Which base model to load (any Hugging Face causal LM).
    - Which environment to train in.
    - LoRA + GRPO hyperparameters.
    - Where to log and checkpoint.

The config schema is defined in :mod:`rhscope.recipes.config`; the runner
that materializes it and drives TRL's ``GRPOTrainer`` lives in
:mod:`rhscope.recipes.grpo`.

Nothing in this package names a specific model, dataset, or architecture -
all of those are inputs. The ``recipes/grpo_default.yaml`` file in the repo
root supplies sensible defaults but is just one example of a valid recipe.
"""

from __future__ import annotations

from rhscope.recipes.config import (
    EnvConfig,
    GRPOHyperparameters,
    LoggingConfig,
    LoRAConfig,
    ModelConfig,
    MonitorConfig,
    RecipeConfig,
    load_recipe,
)
from rhscope.recipes.probe_grid import (
    ProbeGridCellResult,
    ProbeGridResult,
    train_probe_grid,
)

__all__ = [
    "EnvConfig",
    "GRPOHyperparameters",
    "LoRAConfig",
    "LoggingConfig",
    "ModelConfig",
    "MonitorConfig",
    "ProbeGridCellResult",
    "ProbeGridResult",
    "RecipeConfig",
    "load_recipe",
    "train_probe_grid",
]
