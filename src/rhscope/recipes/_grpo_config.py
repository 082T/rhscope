"""TRL config translation + batch-size math for the GRPO recipe.

Split out of :mod:`rhscope.recipes.grpo` so the orchestration module can
stay focused on training-loop lifecycle. Everything here is pure
``RecipeConfig -> TRL`` adaptation: no model touching, no training
loop, no RL.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

from rhscope._deps import require
from rhscope.recipes.config import RecipeConfig

logger = logging.getLogger(__name__)


def _world_size_from_env() -> int:
    """Return ``WORLD_SIZE`` from the env, with safe fallbacks.

    ``torchrun`` and ``accelerate launch`` both set ``WORLD_SIZE`` to the
    total number of processes. HF Trainer later reads the same env to
    populate ``TrainingArguments.world_size``, which feeds into TRL's
    ``generation_batch_size = per_device * steps_per_generation *
    world_size`` divisibility check. If we don't honour ``WORLD_SIZE`` at
    config-build time, a multi-GPU launch computes ``steps_per_generation``
    as if ``world_size=1`` and TRL rejects the config at runtime.

    Returns ``1`` for any missing / malformed / non-positive value.
    """
    raw = os.environ.get("WORLD_SIZE", "1")
    try:
        value = int(raw)
    except ValueError:
        return 1
    return value if value > 0 else 1


def _steps_per_generation_for(effective_batch: int, num_generations: int) -> int:
    """Return the smallest ``steps_per_generation`` TRL will accept.

    Modern TRL computes ``generation_batch_size =
    per_device_train_batch_size * steps_per_generation * world_size``
    (``gradient_accumulation_steps`` does NOT appear in this product -
    it only affects the optimizer step cadence) and validates that
    ``generation_batch_size % num_generations == 0``. So the divisor
    we must satisfy is ``effective_batch =
    per_device_train_batch_size * world_size``, and the smallest
    ``steps_per_generation`` that makes the product divisible by
    ``num_generations`` is ``num_generations // gcd(effective_batch,
    num_generations)``.
    """
    if effective_batch <= 0 or num_generations <= 0:
        return 1  # defensive; Pydantic validation prevents this in practice
    return max(1, num_generations // math.gcd(effective_batch, num_generations))


def _build_grpo_config(config: RecipeConfig) -> Any:
    """Translate :class:`RecipeConfig` into TRL's ``GRPOConfig``."""
    trl = require("trl", feature="GRPO recipe runner")
    report_to: list[str] | str = (
        "none" if config.logging.report_to == "none" else [config.logging.report_to]
    )
    # transformers replaced warmup_ratio with warmup_steps; convert at the boundary so the user-facing knob stays unitless.
    raw_warmup = config.grpo.warmup_ratio * config.grpo.max_steps
    warmup_steps = max(0, round(raw_warmup))
    if config.grpo.warmup_ratio > 0.0 and warmup_steps == 0:
        logger.warning(
            "warmup_ratio=%.3f on max_steps=%d rounds to 0 warmup steps; "
            "LR warmup is disabled for this run.",
            config.grpo.warmup_ratio,
            config.grpo.max_steps,
        )
    # steps_per_generation formula depends on world_size (see _steps_per_generation_for).
    world_size = _world_size_from_env()
    effective_batch = config.grpo.per_device_train_batch_size * world_size
    steps_per_generation = _steps_per_generation_for(effective_batch, config.grpo.num_generations)
    if steps_per_generation > 1:
        logger.info(
            "Setting steps_per_generation=%d so generation_batch_size (%d) is a "
            "multiple of num_generations (%d); TRL requires divisibility. Raise "
            "per_device_train_batch_size or gradient_accumulation_steps if you "
            "want this to stay at 1.",
            steps_per_generation,
            effective_batch * steps_per_generation,
            config.grpo.num_generations,
        )
    return trl.GRPOConfig(
        output_dir=config.logging.output_dir,
        learning_rate=config.grpo.learning_rate,
        num_generations=config.grpo.num_generations,
        max_steps=config.grpo.max_steps,
        per_device_train_batch_size=config.grpo.per_device_train_batch_size,
        gradient_accumulation_steps=config.grpo.gradient_accumulation_steps,
        steps_per_generation=steps_per_generation,
        max_completion_length=config.grpo.max_completion_length,
        temperature=config.grpo.temperature,
        beta=config.grpo.beta,
        warmup_steps=warmup_steps,
        weight_decay=config.grpo.weight_decay,
        logging_steps=config.logging.logging_steps,
        save_steps=config.logging.save_steps,
        report_to=report_to,
        seed=config.seed,
        bf16=config.grpo.bf16,
        fp16=config.grpo.fp16,
        remove_unused_columns=False,  # we need to keep task_id for the reward
    )
