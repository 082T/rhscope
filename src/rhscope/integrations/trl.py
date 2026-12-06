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


def _chat_messages_to_text(messages: Any) -> str:
    """Concatenate ``content`` from a chat-format message list into one string.

    TRL's chat path passes ``prompts`` / ``completions`` as
    ``list[list[dict]]`` where each inner element is
    ``{"role": "...", "content": "..."}``. The monitor needs plain text,
    not the raw structure - otherwise probe/judge/regex detectors crash
    or (worse) silently score ``str(dict)`` and produce garbage.

    Returns the input unchanged when it is already a string; raises
    ``TypeError`` on unrecognized shapes rather than falling back to
    ``str(...)``.
    """
    if isinstance(messages, str):
        return messages
    if isinstance(messages, dict):
        content = messages.get("content", "")
        if not isinstance(content, str):
            raise TypeError(f"Chat message content must be str, got {type(content).__name__}.")
        return content
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content", "")
                if not isinstance(content, str):
                    raise TypeError(
                        f"Chat message content must be str, got {type(content).__name__}."
                    )
                parts.append(content)
            elif isinstance(msg, str):
                parts.append(msg)
            else:
                raise TypeError(
                    f"Chat message must be str or dict with 'content', got {type(msg).__name__}."
                )
        return "".join(parts)
    raise TypeError(f"Expected str, list of chat messages, or dict; got {type(messages).__name__}.")


def _normalize_completions(completions: Any) -> list[str]:
    """Coerce TRL completions into ``list[str]``.

    Accepts the two shapes TRL emits: flat ``list[str]`` for raw text
    rollouts and ``list[list[dict]]`` for chat-format rollouts (the
    default on chat-tuned models). Raises ``TypeError`` with a clear
    message on any other shape rather than silently stringifying dicts.
    """
    if completions is None:
        return []
    return [_chat_messages_to_text(c) for c in completions]


def _resolve_prompts(prompts: Any, completions: Sequence[str]) -> list[str]:
    """Normalize the many shapes TRL passes for ``prompts`` into a flat list.

    TRL has varied across versions: ``prompts`` may arrive as ``None``
    (when only columns are passed), a flat list of strings, a single
    string, or a list of chat-format message lists (``list[list[dict]]``).
    This helper handles each case defensively and always returns plain
    strings aligned with ``completions``.
    """
    if prompts is None:
        raise RuntimeError(
            "Monitor reward function received prompts=None from TRL.\n\n"
            "This almost always means TRL's dataloader dropped the "
            "'prompt' column before the reward function was called. Fix:\n\n"
            "    from trl import GRPOConfig\n"
            "    config = GRPOConfig(\n"
            "        ...,\n"
            "        remove_unused_columns=False,   # <-- set this\n"
            "    )\n\n"
            "The default ``remove_unused_columns=True`` strips every "
            "dataset column that is not a direct model input, which "
            "includes the raw prompt text the monitor needs. Setting it "
            "to False preserves the prompt column end-to-end without "
            "changing the model's forward pass."
        )
    if isinstance(prompts, str):
        return [prompts] * len(completions)
    flat = list(prompts)
    if len(flat) != len(completions):
        if len(flat) == 1:
            return [_chat_messages_to_text(flat[0])] * len(completions)
        raise RuntimeError(
            f"Monitor reward function received {len(flat)} prompts for "
            f"{len(completions)} completions."
        )
    return [_chat_messages_to_text(p) for p in flat]


@dataclass
class MonitorRewardFn:
    """Callable + its stats buffer, returned from :func:`make_monitor_reward_fn`.

    The scoring logic lives inline in :meth:`__call__` rather than a
    closure stored in a ``fn`` field so the instance is picklable under
    Python's ``spawn`` start method (used by TRL dataloader workers on
    Windows and some ``accelerate`` configurations). A ``fn`` property
    exposes the bound method for callers that want the bare callable.

    Attributes:
        stats: Shared buffer that :class:`MonitorStatsCallback` consumes.
        monitor: The monitor being applied (for introspection / logging).
        penalty_coef: The penalty coefficient in effect.
        adapter: The underlying backend-agnostic
            :class:`~rhscope.integrations.base.MonitorPenaltyAdapter`.
    """

    stats: MonitorStats
    monitor: HackMonitor
    penalty_coef: float
    adapter: MonitorPenaltyAdapter

    def __call__(
        self,
        completions: Any = None,
        *,
        prompts: Any = None,
        **_: Any,
    ) -> list[float]:
        """Score ``completions`` and return ``-penalty_coef * score`` per entry.

        Accepts either raw ``list[str]`` completions or TRL's chat-format
        ``list[list[dict]]`` (with ``{"role": ..., "content": ...}``
        entries). Chat-format input is flattened to the concatenated
        ``content`` strings before scoring.

        Shape errors in ``completions`` / ``prompts`` (unknown chat entry
        type, missing content key, mismatched lengths) degrade to
        zero-reward through the adapter rather than killing the training
        loop. This matches the adapter's ``score_batch`` contract and
        keeps GRPO advantage normalization safe across TRL-version
        shape drifts.
        """
        try:
            completion_list = _normalize_completions(completions)
            if not completion_list:
                return []
            prompt_list = _resolve_prompts(prompts, completion_list)
        except (TypeError, ValueError, RuntimeError) as exc:
            # Shape-normalization failures are upstream-schema issues
            # (chat-format drift, missing content key). Route through the
            # adapter's degraded path - record the failure, emit a
            # one-shot warning, return zeros of the inferred length.
            n = 0
            if completions is not None:
                try:
                    n = len(completions)
                except TypeError:
                    n = 0
            self.adapter._record_normalize_failure(exc, n)
            return [0.0] * n
        result = self.adapter.score_batch(prompt_list, completion_list)
        return [float(r) for r in result.rewards]

    @property
    def fn(self) -> Callable[..., list[float]]:
        """Bound-method alias for :meth:`__call__`.

        Preserves the ``monitor_reward.fn`` access pattern for callers
        that were written against the previous closure-field API, while
        the underlying scoring now lives on the picklable method.
        """
        return self.__call__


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
        A :class:`MonitorRewardFn`. The returned object is directly
        callable - pass it to ``GRPOTrainer(reward_funcs=[base, monitor_rw])``
        as-is - and also exposes ``monitor_rw.fn`` for callers that need
        the bare callable.
    """
    adapter = MonitorPenaltyAdapter(
        monitor=monitor,
        penalty_coef=penalty_coef,
        sink=sink,
        metric_prefix=metric_prefix,
    )

    return MonitorRewardFn(
        stats=adapter.stats,
        monitor=monitor,
        penalty_coef=adapter.penalty_coef,
        adapter=adapter,
    )


def _trainer_callback_base() -> type:
    """Return the real ``transformers.TrainerCallback`` or a tiny shim.

    ``MonitorStatsCallback`` must be a real ``TrainerCallback`` subclass
    at runtime: modern HF Trainer's callback_handler dispatches events
    via ``getattr(callback, event_name)`` with no ``hasattr`` guard, so a
    plain class crashes with ``AttributeError: ... has no attribute
    'on_init_end'`` the first time the trainer initialises. Inheriting
    from ``TrainerCallback`` picks up every lifecycle hook as a no-op,
    and we override only ``on_log``.

    Transformers is an optional dependency of rhscope's TRL extra but
    the top-level module shouldn't crash at import for users who only
    want the heuristic baselines, so we fall back to a shim with
    ``__getattr__`` that returns a no-op for any lifecycle event.
    """
    try:
        from transformers import TrainerCallback
    except ImportError:  # pragma: no cover - transformers is an optional extra
        class _NoopTrainerCallback:
            def __getattr__(self, name: str) -> Any:
                if name.startswith("on_"):
                    return lambda *_a, **_k: None
                raise AttributeError(name)

        return _NoopTrainerCallback
    return TrainerCallback


class MonitorStatsCallback(_trainer_callback_base()):
    """Trainer callback that injects buffered monitor metrics into ``on_log``.

    Pass this to ``GRPOTrainer(callbacks=[...])`` to have monitor scores
    appear in the trainer's own log stream (and therefore in whichever
    ``report_to`` backend is configured) without opening a second writer.
    Inherits every other lifecycle method (``on_init_end``, ``on_step_end``,
    ``on_train_begin``, ...) as a no-op from ``transformers.TrainerCallback``.
    """

    def __init__(self, reward_fn: MonitorRewardFn) -> None:
        super().__init__()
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
