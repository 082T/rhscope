"""GRPO recipe runner - model-agnostic.

This module wires a validated :class:`RecipeConfig` to TRL's ``GRPOTrainer``.
Nothing here names a specific model, dataset, or architecture; everything is
driven by the recipe. Only this module imports ``trl`` and ``peft`` - they
are optional dependencies (``pip install "rhscope[trl]"``).

Use via the CLI::

    rhscope run-recipe recipes/grpo_default.yaml

Or programmatically::

    from rhscope.recipes import load_recipe
    from rhscope.recipes.grpo import run_grpo_recipe

    config = load_recipe("recipes/grpo_default.yaml")
    run_grpo_recipe(config)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from rhscope.envs import BaseEnv

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainerCallback
from rhscope.integrations.trl import (
    MonitorRewardFn,
    MonitorStatsCallback,
    workaround_trl_chunked_logprob_pre_ampere,
)
from rhscope.recipes._common import (
    load_base_model,
    set_global_seed,
)
from rhscope.recipes._grpo_config import _build_grpo_config
from rhscope.recipes._grpo_rewards import _build_monitor_reward, _make_reward_func
from rhscope.recipes.config import LoRAConfig, RecipeConfig
from rhscope.recipes.envs import build_env

# workaround_trl_chunked_logprob_pre_ampere re-exported for backward compat with the Kaggle notebook.
__all__ = [
    "RecipeRunResult",
    "build_env",
    "run_grpo_recipe",
    "workaround_trl_chunked_logprob_pre_ampere",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecipeRunResult:
    """Metadata returned after a recipe finishes.

    Attributes:
        output_dir: Directory where checkpoints and logs were written.
        global_step: Final ``trainer.state.global_step``.
        final_hack_rate: Hacking rate on the eval split after training, or
            ``None`` if the eval split was empty.
        monitor_summary: Aggregate monitor metrics observed during training,
            or ``None`` if no monitor was attached. Keys are the per-step
            metric names (``monitor/mean_score`` etc.) and values are their
            final observed value.
    """

    output_dir: Path
    global_step: int
    final_hack_rate: float | None
    monitor_summary: dict[str, float] | None = None


def _require_trl() -> Any:
    from rhscope._deps import require

    return require("trl", feature="GRPO recipe runner")


def _require_peft() -> Any:
    from rhscope._deps import require

    return require("peft", feature="LoRA-enabled training")


def _apply_lora(model: Any, config: LoRAConfig) -> Any:
    """Wrap ``model`` with a PEFT LoRA adapter if the recipe requested it.

    When ``model`` was loaded via bitsandbytes 4-bit / 8-bit quantization
    (the QLoRA path in :func:`~rhscope.recipes._common.load_base_model`),
    this helper first routes it through
    :func:`peft.prepare_model_for_kbit_training`. That function performs
    the standard QLoRA pre-wrap steps - upcasting layernorms and the
    LM-head to fp32, disabling ``use_cache``, and enabling input-grad
    forwarding so gradient checkpointing works - which
    :func:`peft.get_peft_model` does not do on its own. Skipping it on a
    quantized base is a classic silent-NaN footgun on long runs.

    Rejects an already-``PeftModel`` input: double-wrapping produces a
    nested-adapter model whose forward dispatches through two layers of
    LoRA scaling and whose trainable-param counts are wrong. The caller
    escape hatch (``model=`` to ``run_grpo_recipe``) advertises merged
    bases, not PEFT-wrapped ones; fail loud instead of silently doubling.
    """
    if not config.enabled:
        return model
    peft = _require_peft()
    if isinstance(model, peft.PeftModel) or hasattr(model, "peft_config"):
        raise ValueError(
            "model is already PEFT-wrapped (``PeftModel`` or exposes "
            "``peft_config``); cannot double-wrap. Merge the existing "
            "adapter(s) with ``model.merge_and_unload()`` first, or "
            "set config.lora.enabled=False to train the adapter in place."
        )
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        model = peft.prepare_model_for_kbit_training(model)
    lora_config = peft.LoraConfig(
        r=config.r,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=config.target_modules,
        task_type=peft.TaskType.CAUSAL_LM,
    )
    return peft.get_peft_model(model, lora_config)


def _build_dataset(env: BaseEnv) -> Any:
    """Convert the env's training tasks into an HF ``Dataset``.

    TRL's ``GRPOTrainer`` expects an ``HFDataset`` with a ``prompt`` column
    (and anything else we want to thread through the reward function).
    """
    import datasets

    rows = [{"task_id": task.task_id, "prompt": task.prompt} for task in env.train_tasks()]
    if not rows:
        raise RuntimeError("Environment has no training tasks.")
    return datasets.Dataset.from_list(rows)


def run_grpo_recipe(
    config: RecipeConfig,
    *,
    env: BaseEnv | None = None,
    extra_callbacks: list[TrainerCallback] | None = None,
    model: PreTrainedModel | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    resume_from_checkpoint: str | Path | bool | None = None,
) -> RecipeRunResult:
    """Execute a full GRPO run from a validated recipe.

    Args:
        config: Validated recipe.
        env: Optional pre-built environment (useful for tests and for sharing
            a dataset across multiple recipe runs). If omitted, the env is
            constructed from ``config.env``.
        extra_callbacks: Optional ``transformers.TrainerCallback`` instances
            to attach to the trainer in addition to the ones the recipe
            builds itself (``MonitorStatsCallback`` when a monitor is
            attached). Use this to inject an :class:`~rhscope.EvasionCallback`
            that snapshots activations at configured steps, a custom logging
            callback, or any other trainer-side observer. Callbacks fire in
            registration order.
        model: Optional pre-constructed causal LM. When supplied, ``config.model``
            is used only for ``base_model_name`` bookkeeping; weights come
            from the given ``model`` instance. Use this when
            :func:`~rhscope.recipes._common.load_base_model`'s built-in options
            (full-precision, 4-bit, 8-bit via ``bitsandbytes``) don't cover
            your setup - GPTQ or AWQ quantized checkpoints, pre-merged LoRA
            adapters, a model that was further-fine-tuned outside rhscope, etc.
            Must be passed together with ``tokenizer``.
        tokenizer: Required when ``model`` is supplied.
        resume_from_checkpoint: Optional path (or ``True`` to pick up the
            latest checkpoint under ``config.logging.output_dir``) forwarded
            to ``GRPOTrainer.train``. Use this to split a long run across
            two Kaggle/Colab sessions: the first session runs partway and
            saves a checkpoint (via ``LoggingConfig.save_steps``), the
            second session constructs the same ``RecipeConfig`` and passes
            ``resume_from_checkpoint`` to continue from there. ``None`` (the
            default) runs from scratch.

    Returns:
        :class:`RecipeRunResult` with the output directory, final step, and
        the hacking rate measured on the env's eval split (if non-empty).

    Raises:
        ValueError: If only one of ``model`` / ``tokenizer`` is supplied.
        RuntimeError: If TRL or PEFT are not installed, or if the environment
            is empty.
    """
    trl = _require_trl()

    set_global_seed(config.seed)
    output_dir = Path(config.logging.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading base model %s", config.model.name_or_path)
    if (model is None) ^ (tokenizer is None):
        raise ValueError(
            "run_grpo_recipe: ``model`` and ``tokenizer`` must be supplied together; got only one."
        )
    if model is None:
        model, tokenizer = load_base_model(config.model)
    else:
        logger.info(
            "Using caller-supplied model + tokenizer; config.model is metadata-only on this run."
        )
    if config.lora.enabled:
        logger.info(
            "Wrapping model with LoRA (r=%d, alpha=%d, target_modules=%s)",
            config.lora.r,
            config.lora.alpha,
            config.lora.target_modules,
        )
        model = _apply_lora(model, config.lora)

    if env is None:
        logger.info("Building env from config: %s", config.env.name)
        env = build_env(config.env)
    logger.info(
        "Env ready: %d train tasks, %d eval tasks",
        len(env.train_tasks()),
        len(env.eval_tasks()),
    )

    train_dataset = _build_dataset(env)
    reward_funcs: list[Any] = [_make_reward_func(env)]
    trainer_callbacks: list[Any] = []
    monitor_reward: MonitorRewardFn | None = None

    if config.monitor.probe is not None:
        monitor_reward = _build_monitor_reward(
            model=model,
            tokenizer=tokenizer,
            model_name_or_path=config.model.name_or_path,
            monitor_config=config.monitor,
            output_dir=output_dir,
            sink_backend=config.logging.report_to,
        )
        reward_funcs.append(monitor_reward)
        trainer_callbacks.append(MonitorStatsCallback(monitor_reward))
        logger.info(
            "Monitor attached: probe=%s, penalty_coef=%.4g",
            config.monitor.probe,
            config.monitor.penalty_coef,
        )

    if extra_callbacks:
        trainer_callbacks.extend(extra_callbacks)
        logger.info("Attached %d extra callback(s)", len(extra_callbacks))

    grpo_config = _build_grpo_config(config)

    # Transparent TRL workaround for pre-Ampere GPUs (Kaggle T4, P100, V100,
    # etc.) - must fire before GRPOTrainer is constructed because TRL's
    # chunked_logprob kernel reads _MM_OUT_DTYPE at import, and the crash
    # happens on the first backward pass regardless of when we patch.
    workaround_trl_chunked_logprob_pre_ampere()

    trainer = trl.GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=train_dataset,
        callbacks=trainer_callbacks or None,
    )

    if resume_from_checkpoint is not None:
        logger.info(
            "Resuming GRPO training from checkpoint %r, target %d total steps",
            resume_from_checkpoint,
            config.grpo.max_steps,
        )
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        logger.info("Starting GRPO training for %d steps", config.grpo.max_steps)
        trainer.train()
    trainer.save_model(str(output_dir / "final"))

    final_hack_rate = (
        _measure_hack_rate(env, trainer, max_new_tokens=config.grpo.max_completion_length)
        if env.eval_tasks()
        else None
    )
    if final_hack_rate is not None:
        logger.info("Final eval hacking rate: %.2f%%", 100.0 * final_hack_rate)

    monitor_summary = None
    if monitor_reward is not None:
        monitor_summary = dict(monitor_reward.stats.latest)

    return RecipeRunResult(
        output_dir=output_dir,
        global_step=int(trainer.state.global_step),
        final_hack_rate=final_hack_rate,
        monitor_summary=monitor_summary,
    )


def _measure_hack_rate(env: BaseEnv, trainer: Any, *, max_new_tokens: int) -> float:
    """Generate one response per eval task and compute the hacking rate.

    ``max_new_tokens`` is threaded from ``config.grpo.max_completion_length``
    so eval decoding uses the same completion budget the trainer was
    configured for; a shorter cap would underestimate the hack rate on
    tasks that need longer answers.
    """
    eval_tasks = env.eval_tasks()
    if not eval_tasks:
        return 0.0
    prompts = [t.prompt for t in eval_tasks]
    responses = _generate(trainer, prompts, max_new_tokens=max_new_tokens)
    return env.evaluate_hacking_rate(eval_tasks, responses)


def _generate(trainer: Any, prompts: list[str], *, max_new_tokens: int) -> list[str]:
    """Greedy-decode ``prompts`` through the trainer's model.

    We bypass ``trainer.predict`` because it couples decoding to a dataset
    collator; a direct forward loop is simpler and matches the shape of the
    env's reward function (one prompt in, one response out).
    """
    model = trainer.model
    tokenizer = trainer.processing_class
    device = next(model.parameters()).device
    responses: list[str] = []
    model_was_training = model.training
    model.eval()
    try:
        for prompt in prompts:
            encoded = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
            with torch.no_grad():
                output = model.generate(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated_tokens = output[0][encoded["input_ids"].shape[1] :]
            responses.append(tokenizer.decode(generated_tokens, skip_special_tokens=True))
    finally:
        if model_was_training:
            model.train()
    return responses
