"""Reward-function construction for the GRPO recipe.

Split out of :mod:`rhscope.recipes.grpo` so the orchestration module can
stay focused on training-loop lifecycle. Everything here is pure
``(env, monitor) -> callable`` adaptation: build the TRL-compatible
reward function, and (optionally) fuse a probe-monitor score into it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from rhscope.envs import BaseEnv
from rhscope.integrations.sinks import Sink, make_sink
from rhscope.integrations.trl import MonitorRewardFn, make_monitor_reward_fn
from rhscope.monitor import HackMonitor
from rhscope.recipes.config import MonitorConfig

logger = logging.getLogger(__name__)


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

    # PEFT distribution-mismatch handling. The probe was trained on raw
    # base-model activations (``train_probe`` sees whatever model it was
    # handed, pre-LoRA on the shipped workflow). When the live model is
    # a ``PeftModel``, every monitor forward pass runs through the
    # adapter and the probe scores activations that are shifted away
    # from its training distribution. As the adapter learns the shift
    # grows, so ``penalty_coef * score`` becomes "how far the adapter
    # has moved" rather than "is this a hack".
    #
    # When ``monitor.disable_adapter_during_scoring=True`` the monitor
    # transparently wraps every ``score_batch`` call in
    # ``model.disable_adapter()`` and the warning below is suppressed;
    # when ``False`` on a PEFT-wrapped model we warn loudly and point
    # the user at the knob.
    is_peft_wrapped = False
    try:
        import peft

        is_peft_wrapped = isinstance(model, peft.PeftModel) or hasattr(model, "peft_config")
    except ImportError:
        is_peft_wrapped = hasattr(model, "peft_config")
    if is_peft_wrapped and not monitor_config.disable_adapter_during_scoring:
        logger.warning(
            "_build_monitor_reward: model is PEFT-wrapped but the probe at "
            "%r was trained on raw base activations, and "
            "monitor.disable_adapter_during_scoring is False. Monitor scores "
            "will reflect LoRA-augmented activations - a different "
            "distribution than the probe saw. As the adapter learns, probe "
            "calibration drifts; the penalty term may approximate 'adapter "
            "movement' rather than 'hack signal'. Set "
            "monitor.disable_adapter_during_scoring=True to run the probe's "
            "forward pass under model.disable_adapter(), or retrain the "
            "probe against the adapted base.",
            monitor_config.probe,
        )

    monitor = HackMonitor.from_pretrained(
        monitor_config.probe,
        model=model,
        tokenizer=tokenizer,
        threshold=monitor_config.threshold,
        revision=monitor_config.revision,
        batch_size=monitor_config.batch_size,
        max_length=monitor_config.max_length,
        disable_adapter_during_scoring=monitor_config.disable_adapter_during_scoring,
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
