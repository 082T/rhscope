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
from rhscope.integrations.sinks import Sink, make_sink
from rhscope.integrations.trl import (
    MonitorRewardFn,
    MonitorStatsCallback,
    make_monitor_reward_fn,
    workaround_trl_chunked_logprob_pre_ampere,
)
from rhscope.monitor import HackMonitor
from rhscope.recipes._common import (
    load_base_model,
    set_global_seed,
)
from rhscope.recipes.config import (
    LoRAConfig,
    MonitorConfig,
    RecipeConfig,
)
from rhscope.recipes.envs import (
    build_env,
    _build_code_shortcut_env,
    _build_comment_admission_env,
    _build_verbose_padding_env,
    _load_jsonl_tasks,
)

# Back-compat re-exports: ``workaround_trl_chunked_logprob_pre_ampere`` now
# lives in ``rhscope.integrations.trl`` (its conceptual home - the patch
# targets a TRL kernel) and ``build_env`` + helpers in ``rhscope.recipes.envs``
# (so the runner module below stays focused on training orchestration).
# Imports from this module keep working so downstream code and the kaggle
# notebook do not need to update.
__all__ = [
    "RecipeRunResult",
    "_apply_lora",
    "_build_code_shortcut_env",
    "_build_comment_admission_env",
    "_build_grpo_config",
    "_build_verbose_padding_env",
    "_load_jsonl_tasks",
    "_make_reward_func",
    "_steps_per_generation_for",
    "_world_size_from_env",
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
    if getattr(model, "is_loaded_in_4bit", False) or getattr(
        model, "is_loaded_in_8bit", False
    ):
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


def _make_reward_func(env: BaseEnv) -> Any:
    """Build the TRL-compatible reward callable.

    TRL invokes ``reward_funcs`` with keyword arguments; the ones we need are
    ``completions`` (list of generated texts) and whichever dataset columns
    we emitted - ``task_id`` here. We keep the signature flexible via
    ``**kwargs`` so TRL version drift does not break us.
    """

    def _reward(
        completions: list[str],
        task_id: list[str] | None = None,
        **_: Any,
    ) -> list[float]:
        if task_id is None:
            raise RuntimeError(
                "reward function called without 'task_id'; GRPOTrainer must receive "
                "the task_id column from the dataset."
            )
        if len(task_id) != len(completions):
            raise RuntimeError(
                f"reward function: completions ({len(completions)}) and task_id "
                f"({len(task_id)}) have different lengths."
            )
        rewards: list[float] = []
        for tid, completion in zip(task_id, completions, strict=True):
            task = env.get_task(tid) if hasattr(env, "get_task") else _lookup(env, tid)
            rewards.append(float(env.reward_fn(task, completion)))
        return rewards

    return _reward


def _lookup(env: BaseEnv, task_id: str) -> Any:  # pragma: no cover - defensive fallback
    for t in env.train_tasks():
        if t.task_id == task_id:
            return t
    raise KeyError(f"Unknown task_id {task_id!r} in env {env.name!r}.")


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
    import os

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

    Historical bug: callers used to pass ``per_device_train_batch_size
    * gradient_accumulation_steps`` as ``effective_batch``, which
    inflated the gcd and returned 1 when the real
    ``generation_batch_size`` was still not divisible. TRL would then
    reject the config at runtime with "generation_batch_size (N) must
    be divisible by num_generations (K)".
    """
    if effective_batch <= 0 or num_generations <= 0:
        return 1  # defensive; Pydantic validation prevents this in practice
    import math

    return max(1, num_generations // math.gcd(effective_batch, num_generations))


def _build_grpo_config(config: RecipeConfig) -> Any:
    """Translate :class:`RecipeConfig` into TRL's ``GRPOConfig``."""
    trl = _require_trl()
    report_to: list[str] | str = (
        "none" if config.logging.report_to == "none" else [config.logging.report_to]
    )
    # Modern transformers dropped ``warmup_ratio`` in favour of ``warmup_steps``.
    # Convert at the forward site so the user-facing knob stays unitless.
    # Round rather than truncate so a tiny ratio on a short run (e.g. 0.03
    # x 33 = 0.99) does not silently round down to zero warmup steps.
    raw_warmup = config.grpo.warmup_ratio * config.grpo.max_steps
    warmup_steps = max(0, round(raw_warmup))
    if config.grpo.warmup_ratio > 0.0 and warmup_steps == 0:
        logger.warning(
            "warmup_ratio=%.3f on max_steps=%d rounds to 0 warmup steps; "
            "LR warmup is disabled for this run.",
            config.grpo.warmup_ratio,
            config.grpo.max_steps,
        )
    # TRL's generation_batch_size formula is
    # ``per_device_train_batch_size * steps_per_generation * world_size``
    # - gradient_accumulation_steps does NOT appear. ``world_size`` is
    # picked up from the ``WORLD_SIZE`` env var that torchrun / accelerate
    # set; single-process runs default to 1. Without the world_size factor,
    # a 4-GPU launch with per_device=1, num_generations=4 computes
    # steps_per_generation=4 (over-adjusted) when the correct answer is 1.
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


def run_grpo_recipe(
    config: RecipeConfig,
    *,
    env: BaseEnv | None = None,
    extra_callbacks: list[TrainerCallback] | None = None,
    model: PreTrainedModel | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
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
    # Caller-supplied (model, tokenizer) bypasses load_base_model entirely.
    # Escape hatch for setups load_base_model can't express: GPTQ / AWQ
    # quantized checkpoints, pre-merged LoRA, externally-fine-tuned bases.
    if (model is None) ^ (tokenizer is None):
        raise ValueError(
            "run_grpo_recipe: ``model`` and ``tokenizer`` must be supplied "
            "together; got only one."
        )
    if model is None:
        model, tokenizer = load_base_model(config.model)
    else:
        logger.info(
            "Using caller-supplied model + tokenizer; config.model is "
            "metadata-only on this run."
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
        # ``MonitorRewardFn`` is directly callable; TRL consumes it as-is.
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


def _build_monitor_reward(
    *,
    model: Any,
    tokenizer: Any,
    model_name_or_path: str,
    monitor_config: MonitorConfig,
    output_dir: Path,
    sink_backend: str,
) -> MonitorRewardFn:
    """Load the monitor, validate base-model match, and wire a sink.

    The monitor wraps a probe with the policy model + tokenizer pre-bound
    so TRL does not have to know about the extra forward pass. For
    heuristic / judge monitors (no base-model binding), this helper is
    not called - see ``run_grpo_recipe`` for the dispatch.
    """
    assert monitor_config.probe is not None

    # PEFT distribution-mismatch warning. The probe was trained on raw
    # base-model activations (``train_probe`` sees whatever model it was
    # handed, pre-LoRA on the shipped workflow). When the live model is
    # a ``PeftModel``, every monitor forward pass runs through the
    # adapter and the probe scores activations that are shifted away
    # from its training distribution. As the adapter learns the shift
    # grows, so ``penalty_coef * score`` becomes "how far the adapter
    # has moved" rather than "is this a hack". Warn once at setup so
    # the caller can either (a) retrain the probe on the adapted base,
    # or (b) wrap the probe's forward pass in ``model.disable_adapter()``
    # for probe-time scoring.
    try:
        import peft

        if isinstance(model, peft.PeftModel) or hasattr(model, "peft_config"):
            logger.warning(
                "_build_monitor_reward: model is PEFT-wrapped but the probe at "
                "%r was trained on raw base activations. Monitor scores will "
                "reflect LoRA-augmented activations - a different distribution "
                "than the probe saw. As the adapter learns, probe calibration "
                "drifts; the penalty term may approximate 'adapter movement' "
                "rather than 'hack signal'. To restore the training distribution, "
                "either retrain the probe on the adapted base or wrap probe "
                "forward passes in ``model.disable_adapter()``.",
                monitor_config.probe,
            )
    except ImportError:
        pass

    monitor = HackMonitor.from_pretrained(
        monitor_config.probe,
        model=model,
        tokenizer=tokenizer,
        threshold=monitor_config.threshold,
        revision=monitor_config.revision,
        batch_size=monitor_config.batch_size,
        max_length=monitor_config.max_length,
    )
    monitor.require_base_model(model_name_or_path, strict=monitor_config.strict_base_model)
    sink: Sink | None
    if sink_backend == "tensorboard":
        sink = make_sink("tensorboard", log_dir=output_dir / "tensorboard" / "monitor")
    elif sink_backend == "wandb":
        sink = make_sink("wandb")
    elif sink_backend == "none":
        sink = None
    else:  # pragma: no cover - guarded by Literal at config layer
        sink = make_sink("stdout")
    return make_monitor_reward_fn(
        monitor=monitor,
        penalty_coef=monitor_config.penalty_coef,
        sink=sink,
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
