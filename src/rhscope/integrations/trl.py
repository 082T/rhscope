"""TRL integration - monitor-driven reward penalty for rollout-based RL.

Thin adapter over
:class:`rhscope.integrations.base.MonitorPenaltyAdapter`. The adapter
delegates scoring to ``monitor.score_batch``, so this integration works
identically for heuristic monitors, judge monitors, probe monitors, and
composite monitors - no framework-level branching on detector type.

TRL's :class:`trl.GRPOTrainer` accepts a *list* of reward functions and
sums their outputs. We register the monitor-penalty callable there and
return negative values proportional to the monitor's score - no
subclassing of the trainer, no fragile callback hooks into TRL internals.

Public entry points:

    :func:`make_monitor_reward_fn` - builds a reward callable + stats
    buffer matching the TRL signature.

    :func:`MonitorStatsCallback` - a :class:`transformers.TrainerCallback`
    that flushes buffered metrics on every ``on_log`` event so monitor
    scores appear in TensorBoard / stdout alongside the trainer's own
    metrics.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from rhscope.integrations.base import (
    MetricBuffer,
    MonitorPenaltyAdapter,
    MonitorStats,
)
from rhscope.integrations.sinks import Sink
from rhscope.monitor import HackMonitor

logger = logging.getLogger(__name__)


def _resolve_prompts(prompts: Any, completions: Sequence[str]) -> list[str]:
    """Normalize the many shapes TRL passes for ``prompts`` into a flat list.

    TRL has varied across versions: ``prompts`` may arrive as ``None`` (when
    only columns are passed), a flat list of strings, or a list aligned with
    completions. This helper handles each case defensively.
    """
    if prompts is None:
        raise RuntimeError(
            "Monitor reward function requires prompts to be present. Pass the "
            "'prompts' column into GRPOTrainer's dataset and leave "
            "remove_unused_columns=False in GRPOConfig."
        )
    if isinstance(prompts, str):
        return [prompts] * len(completions)
    flat = list(prompts)
    if len(flat) != len(completions):
        if len(flat) == 1:
            return flat * len(completions)
        raise RuntimeError(
            f"Monitor reward function received {len(flat)} prompts for "
            f"{len(completions)} completions."
        )
    return [str(p) for p in flat]


@dataclass
class MonitorRewardFn:
    """Callable + its stats buffer, returned from :func:`make_monitor_reward_fn`.

    Attributes:
        fn: The reward callable TRL invokes.
        stats: Shared buffer that :class:`MonitorStatsCallback` consumes.
        monitor: The monitor being applied (for introspection / logging).
        penalty_coef: The penalty coefficient in effect.
        adapter: The underlying backend-agnostic
            :class:`~rhscope.integrations.base.MonitorPenaltyAdapter`.
    """

    fn: Callable[..., list[float]]
    stats: MonitorStats
    monitor: HackMonitor
    penalty_coef: float
    adapter: MonitorPenaltyAdapter


def make_monitor_reward_fn(
    monitor: HackMonitor,
    *,
    penalty_coef: float = 0.0,
    sink: Sink | None = None,
    metric_prefix: str = "monitor",
) -> MonitorRewardFn:
    """Build a TRL-compatible reward function that applies ``monitor`` as a penalty.

    Works with **any** monitor - heuristics, judge, probe, or composite.
    The monitor owns whatever model / tokenizer it needs internally (probes
    own their policy reference; judges own their judge model; heuristics
    own nothing). The reward function is therefore model-agnostic at the
    TRL layer.

    The resulting callable returns ``-penalty_coef * monitor.score`` per
    completion. Pair it with your base reward function in
    ``GRPOTrainer(reward_funcs=[base, monitor_rw])`` - TRL sums the
    outputs, so a negative value from this function subtracts from the
    base reward.

    Args:
        monitor: Loaded :class:`HackMonitor`.
        penalty_coef: Coefficient applied to monitor scores. ``0.0`` makes
            this function a pure *logger* that always returns zero rewards.
        sink: Optional metric sink.
        metric_prefix: Namespace for logged metrics.

    Returns:
        A :class:`MonitorRewardFn` (acts as a callable via ``.fn``).
    """
    adapter = MonitorPenaltyAdapter(
        monitor=monitor,
        penalty_coef=penalty_coef,
        sink=sink,
        metric_prefix=metric_prefix,
    )

    def reward_fn(
        completions: list[str],
        *,
        prompts: Any = None,
        **_: Any,
    ) -> list[float]:
        """Score ``completions`` and return ``-penalty_coef * score`` per entry."""
        if not completions:
            return []
        prompt_list = _resolve_prompts(prompts, completions)
        result = adapter.score_batch(prompt_list, list(completions))
        return [float(r) for r in result.rewards]

    return MonitorRewardFn(
        fn=reward_fn,
        stats=adapter.stats,
        monitor=monitor,
        penalty_coef=adapter.penalty_coef,
        adapter=adapter,
    )


class MonitorStatsCallback:
    """Trainer callback that injects buffered monitor metrics into ``on_log``.

    Pass this to ``GRPOTrainer(callbacks=[...])`` to have monitor scores
    appear in the trainer's own log stream (and therefore in whichever
    ``report_to`` backend is configured) without opening a second writer.
    """

    def __init__(self, reward_fn: MonitorRewardFn) -> None:
        self._stats = reward_fn.stats

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **_: Any,
    ) -> Any:
        """Drain the monitor stats buffer into the trainer's ``logs`` dict."""
        if logs is None:
            return control
        snapshot: MetricBuffer = self._stats.consume()
        for key, value in snapshot.items():
            logs.setdefault(key, value)
        return control
