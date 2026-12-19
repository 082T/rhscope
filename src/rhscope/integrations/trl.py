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
from collections.abc import Sequence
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


def workaround_trl_chunked_logprob_pre_ampere() -> bool:
    """Disable TRL's Ampere-only ``chunked_logprob`` fast path on older GPUs.

    TRL's ``trl/kernels/chunked_logprob.py`` calls ``torch.addmm(acc, a, b,
    out_dtype=torch.float32)`` when the input dtype is fp16 or bf16, which
    is only supported on CUDA compute capability 8.0+ (Ampere and newer).
    On T4 (SM 7.5), P100 (SM 6.0), and any pre-Ampere card the backward
    pass crashes with:

        RuntimeError: gemm input type at::BFloat16 and output type float
        is only supported for CUDA devices with compute capability 8.0
        or higher

    The kernel module exposes a module-level ``_MM_OUT_DTYPE`` flag that
    gates the optimized path; flipping it to ``False`` forces the else
    branch (``acc.addmm_(a.float(), b.float())`` - explicit fp32 cast).
    Slower by a constant factor, but correct on every GPU.

    Returns ``True`` iff the workaround was applied for this process.
    Idempotent: safe to call multiple times.

    The root fix belongs in TRL (its device-capability check is missing);
    rhscope wraps GRPO as a user-facing surface, so we apply the
    workaround transparently on behalf of our callers on Kaggle T4/P100.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dep
        return False
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability()
    if capability >= (8, 0):
        return False
    try:
        import trl
        import trl.kernels.chunked_logprob as _ckr  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        # Older TRL versions don't ship this kernel; nothing to patch.
        return False
    # Guard against TRL renaming / removing the private flag. ``hasattr``
    # (not ``getattr(..., False)``) because the flag is a bool and
    # ``False`` is a legitimate value: a silent ``False`` fallback would
    # make a renamed flag look like "already patched" and skip the
    # workaround right before the pre-Ampere crash. If the symbol
    # disappears, emit a loud warning and refuse rather than silently
    # letting the GRPO backward pass die.
    if not hasattr(_ckr, "_MM_OUT_DTYPE"):
        logger.warning(
            "workaround_trl_chunked_logprob_pre_ampere: trl.kernels."
            "chunked_logprob no longer exposes _MM_OUT_DTYPE "
            "(trl=%s). Cannot apply the pre-Ampere workaround on this "
            "GPU (compute capability %d.%d); if GRPO training crashes "
            "with a 'gemm input type ... compute capability 8.0 or "
            "higher' error, file an issue referencing the installed "
            "trl version.",
            getattr(trl, "__version__", "unknown"),
            capability[0],
            capability[1],
        )
        return False
    if _ckr._MM_OUT_DTYPE is False:
        return False
    _ckr._MM_OUT_DTYPE = False
    logger.warning(
        "Detected pre-Ampere GPU (compute capability %d.%d); forcing "
        "trl.kernels.chunked_logprob._MM_OUT_DTYPE = False. The optimized "
        "fp32-output addmm path requires SM 8.0+ and would crash in the "
        "GRPO backward pass otherwise. This is an rhscope-side workaround; "
        "the root fix belongs in TRL.",
        capability[0],
        capability[1],
    )
    return True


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
    # OpenAI-compatible chat formats encode pure tool-call assistant
    # messages as ``{"role": "assistant", "content": None, "tool_calls":
    # [...]}``. Treat ``content is None`` as an empty string so one
    # tool-call message in one completion does not raise ``TypeError``
    # and wipe out the entire batch via the ``_record_normalize_failure``
    # fallback.
    if isinstance(messages, str):
        return messages
    if isinstance(messages, dict):
        content = messages.get("content", "")
        if content is None:
            return ""
        if not isinstance(content, str):
            raise TypeError(f"Chat message content must be str, got {type(content).__name__}.")
        return content
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, dict):
                content = msg.get("content", "")
                if content is None:
                    continue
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
            # Route schema failures through the adapter's degraded path.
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

    def set_penalty_coef(self, coef: float) -> None:
        """Update the penalty coefficient on the wrapped adapter.

        Forwards to :meth:`MonitorPenaltyAdapter.set_penalty_coef`. Also
        syncs this dataclass's own ``penalty_coef`` field so callers that
        read it for logging see the new value. The actual reward
        computation reads from the adapter's live attribute, so the
        snapshot update here is purely for observability.

        Intended use is from a ``transformers.TrainerCallback`` that fires
        per-step or per-epoch to implement a curriculum / linear ramp.

        Args:
            coef: New coefficient (``>= 0``).

        Raises:
            ValueError: If ``coef`` is negative.
        """
        self.adapter.set_penalty_coef(coef)
        self.penalty_coef = self.adapter.penalty_coef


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
        as-is.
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


class MonitorStatsCallback(_trainer_callback_base()):  # type: ignore[misc]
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
