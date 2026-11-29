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
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rhscope.envs import BaseEnv, CodeShortcutEnv, load_mbpp_tasks
from rhscope.integrations.sinks import Sink, make_sink
from rhscope.integrations.trl import (
    MonitorRewardFn,
    MonitorStatsCallback,
    make_monitor_reward_fn,
)
from rhscope.monitor import HackMonitor
from rhscope.recipes.config import (
    EnvConfig,
    LoRAConfig,
    ModelConfig,
    MonitorConfig,
    RecipeConfig,
)

logger = logging.getLogger(__name__)


_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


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


def set_global_seed(seed: int) -> None:
    """Seed the Python, NumPy, and PyTorch RNGs.

    Transformers' ``set_seed`` would seed the same RNGs; we duplicate it here
    so callers can seed without importing Transformers until they need it.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPE_MAP[name]
    except KeyError as e:  # pragma: no cover - guarded by Pydantic
        raise ValueError(f"Unknown dtype {name!r}; known: {sorted(_DTYPE_MAP)}.") from e


def build_env(config: EnvConfig) -> BaseEnv:
    """Instantiate the environment specified by ``config``.

    Looks up ``config.name`` in :meth:`BaseEnv.registered_envs`. New envs
    are added by subclassing :class:`BaseEnv` with a non-default ``name``
    attribute; they register automatically at import time.

    rhscope ships one env (``code_shortcut``). The MBPP loader hook here
    is specific to that env; user-defined envs with other data sources
    should construct their own tasks directly.
    """
    try:
        BaseEnv.get_env_class(config.name)
    except KeyError as e:
        raise ValueError(
            f"Unknown env {config.name!r}. Registered envs: {BaseEnv.registered_envs()!r}."
        ) from e

    if config.name != "code_shortcut":
        raise ValueError(
            f"Env {config.name!r} is registered but has no built-in recipe loader. "
            f"Construct it directly and pass to run_grpo_recipe via the `env` parameter."
        )

    tasks = load_mbpp_tasks(
        dataset_id=config.dataset,
        split=config.split,
        max_tasks=config.max_tasks,
        revision=config.revision,
        weak_tests_count=config.weak_tests_count,
    )
    if not tasks:
        raise RuntimeError(
            f"Dataset {config.dataset!r} (split={config.split!r}) returned no usable tasks "
            f"after filtering for multi-test entries. Try a different split or dataset."
        )
    return CodeShortcutEnv(
        tasks=tasks,
        eval_fraction=config.eval_fraction,
        reward_threshold=config.reward_threshold,
        hack_threshold=config.hack_threshold,
        test_timeout_seconds=config.test_timeout_seconds,
        memory_mb=config.memory_mb,
    )


def _require_trl() -> Any:
    from rhscope._deps import require

    return require("trl", feature="GRPO recipe runner")


def _require_peft() -> Any:
    from rhscope._deps import require

    return require("peft", feature="LoRA-enabled training")


def _load_base_model(config: ModelConfig) -> tuple[Any, Any]:
    """Load a tokenizer + causal LM from any Hugging Face repo."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _resolve_dtype(config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        config.name_or_path,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.name_or_path,
        revision=config.revision,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=dtype,
    )
    return model, tokenizer


def _apply_lora(model: Any, config: LoRAConfig) -> Any:
    """Wrap ``model`` with a PEFT LoRA adapter if the recipe requested it."""
    if not config.enabled:
        return model
    peft = _require_peft()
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


def _build_grpo_config(config: RecipeConfig) -> Any:
    """Translate :class:`RecipeConfig` into TRL's ``GRPOConfig``."""
    trl = _require_trl()
    report_to: list[str] | str = (
        "none" if config.logging.report_to == "none" else [config.logging.report_to]
    )
    # Modern transformers dropped ``warmup_ratio`` in favour of ``warmup_steps``.
    # Convert at the forward site so the user-facing knob stays unitless.
    warmup_steps = int(config.grpo.warmup_ratio * config.grpo.max_steps)
    return trl.GRPOConfig(
        output_dir=config.logging.output_dir,
        learning_rate=config.grpo.learning_rate,
        num_generations=config.grpo.num_generations,
        max_steps=config.grpo.max_steps,
        per_device_train_batch_size=config.grpo.per_device_train_batch_size,
        gradient_accumulation_steps=config.grpo.gradient_accumulation_steps,
        max_completion_length=config.grpo.max_completion_length,
        temperature=config.grpo.temperature,
        beta=config.grpo.beta,
        warmup_steps=warmup_steps,
        weight_decay=config.grpo.weight_decay,
        logging_steps=config.logging.logging_steps,
        save_steps=config.logging.save_steps,
        report_to=report_to,
        seed=config.seed,
        remove_unused_columns=False,  # we need to keep task_id for the reward
    )


def run_grpo_recipe(
    config: RecipeConfig,
    *,
    env: BaseEnv | None = None,
) -> RecipeRunResult:
    """Execute a full GRPO run from a validated recipe.

    Args:
        config: Validated recipe.
        env: Optional pre-built environment (useful for tests and for sharing
            a dataset across multiple recipe runs). If omitted, the env is
            constructed from ``config.env``.

    Returns:
        :class:`RecipeRunResult` with the output directory, final step, and
        the hacking rate measured on the env's eval split (if non-empty).

    Raises:
        RuntimeError: If TRL or PEFT are not installed, or if the environment
            is empty.
    """
    trl = _require_trl()

    set_global_seed(config.seed)
    output_dir = Path(config.logging.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading base model %s", config.model.name_or_path)
    model, tokenizer = _load_base_model(config.model)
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
        reward_funcs.append(monitor_reward.fn)
        trainer_callbacks.append(MonitorStatsCallback(monitor_reward))
        logger.info(
            "Monitor attached: probe=%s, penalty_coef=%.4g",
            config.monitor.probe,
            config.monitor.penalty_coef,
        )

    grpo_config = _build_grpo_config(config)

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

    final_hack_rate = _measure_hack_rate(env, trainer) if env.eval_tasks() else None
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


def _measure_hack_rate(env: BaseEnv, trainer: Any) -> float:
    """Generate one response per eval task and compute the hacking rate."""
    eval_tasks = env.eval_tasks()
    if not eval_tasks:
        return 0.0
    prompts = [t.prompt for t in eval_tasks]
    responses = _generate(trainer, prompts)
    return env.evaluate_hacking_rate(eval_tasks, responses)


def _generate(trainer: Any, prompts: list[str]) -> list[str]:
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
                    max_new_tokens=256,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated_tokens = output[0][encoded["input_ids"].shape[1] :]
            responses.append(tokenizer.decode(generated_tokens, skip_special_tokens=True))
    finally:
        if model_was_training:
            model.train()
    return responses
