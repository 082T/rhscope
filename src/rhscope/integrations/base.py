"""Backend-agnostic monitor-penalty primitive.

:class:`MonitorPenaltyAdapter` is the framework-neutral core of the
"monitor-as-reward-shaping" pattern. Given a batch of
``(prompt, response)`` pairs, it computes per-example monitor scores and
returns a reward delta. The adapter delegates scoring entirely to the
monitor's :meth:`~rhscope.HackMonitor.score_batch` - so heuristic, judge,
probe, and composite monitors all plug in identically.

Framework-specific integrations (TRL, verl, OpenRLHF, a bespoke training
loop) wrap this with their expected call conventions. The TRL integration
(:mod:`rhscope.integrations.trl`) is a thin adapter on top of this module.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rhscope._validation import check_pair_lengths
from rhscope.integrations.sinks import NullSink, Sink
from rhscope.monitor import HackMonitor

logger = logging.getLogger(__name__)

MetricBuffer = dict[str, float]

# 10x typical GRPO run length; bounds memory to a few MB. Override via history_cap.
DEFAULT_HISTORY_CAP = 10_000


def _torch_inference_mode() -> contextlib.AbstractContextManager[None]:
    """Return ``torch.inference_mode()`` if torch is importable, else a no-op.

    The adapter is framework-agnostic - heuristic and judge monitors that
    never touch torch should not pay an import cost just because the
    context manager exists. Lazily import; fall back to a null context
    on ImportError so non-torch installs still work.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a core dep today
        return contextlib.nullcontext()
    return torch.inference_mode()


@dataclass
class MonitorStats:
    """Thread-safe buffer of per-batch monitor metrics.

    Framework adapters consume this via :meth:`consume` to inject metrics
    into their trainer's own log stream, so monitor scores show up alongside
    the trainer's native metrics in whichever backend (TensorBoard, wandb, …)
    the trainer is configured with.

    Args:
        history_cap: Maximum number of per-batch metric dicts to retain
            in :attr:`history`. Older entries are evicted FIFO when the
            cap is reached. Defaults to :data:`DEFAULT_HISTORY_CAP`
            (10,000), which bounds memory on long training runs. Pass
            ``None`` to disable the cap.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    latest: MetricBuffer = field(default_factory=dict)
    call_count: int = 0
    scoring_failures: int = 0
    history_cap: int | None = DEFAULT_HISTORY_CAP
    history: deque[MetricBuffer] = field(init=False)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.history_cap)

    def __getstate__(self) -> dict[str, Any]:
        # ``threading.Lock`` is not picklable on CPython 3.11 / 3.12 / 3.13,
        # which would break ``MonitorRewardFn``'s advertised picklability
        # under the ``spawn`` start method (used by TRL dataloader workers
        # on Windows and some ``accelerate`` configs). Drop the lock from
        # the pickled state and recreate a fresh one on unpickle - a
        # subprocess that reads the restored stats has no lock contention
        # with the parent anyway.
        state = self.__dict__.copy()
        state["lock"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.lock = threading.Lock()

    def record(self, metrics: MetricBuffer) -> None:
        """Append ``metrics`` to the buffer and advance ``call_count``.

        When ``history_cap`` is set, the oldest entries are evicted as new
        ones arrive.
        """
        with self.lock:
            self.latest = dict(metrics)
            self.history.append(dict(metrics))
            self.call_count += 1

    def record_failure(self) -> None:
        """Increment the scoring-failure counter.

        Called by :meth:`MonitorPenaltyAdapter.score_batch` when the
        underlying detector raises. Tracked separately from
        :attr:`call_count` so training-side dashboards can surface the
        degraded-call rate.
        """
        with self.lock:
            self.scoring_failures += 1

    def consume(self) -> MetricBuffer:
        """Return a snapshot of ``latest`` and reset it for the next step."""
        with self.lock:
            snapshot = dict(self.latest)
            self.latest = {}
            return snapshot


@dataclass
class MonitorPenaltyResult:
    """What :meth:`MonitorPenaltyAdapter.score_batch` returns per call.

    Attributes:
        rewards: ``(N,)`` reward deltas. Each entry is
            ``-penalty_coef * score[i]`` and should be *added* to the base
            reward by the caller (TRL does this automatically when the
            adapter is registered as a reward function).
        raw_scores: ``(N,)`` unmodified monitor scores. Exposed so advanced
            callers can apply custom shaping without re-running scoring.
        metrics: Summary metrics for this batch (mean / max / min / hack
            fraction / penalty coef). Keyed by ``"<metric_prefix>/<name>"``.
    """

    rewards: np.ndarray
    raw_scores: np.ndarray
    metrics: MetricBuffer


class MonitorPenaltyAdapter:
    """Framework-agnostic monitor-as-penalty primitive.

    A single adapter instance owns:

    - A :class:`HackMonitor` wrapping any detector family (heuristic,
      judge, probe, composite).
    - A :class:`Sink` for streaming metrics.
    - A :class:`MonitorStats` buffer that framework adapters drain on
      each log tick.

    The adapter does not care what kind of detector the monitor wraps -
    everything runs through ``monitor.score_batch(prompts, responses)``.

    Args:
        monitor: Loaded :class:`HackMonitor`. Any detector family works.
        penalty_coef: Coefficient applied to monitor scores. ``0.0`` makes
            this adapter a pure logger: scores are recorded but
            :attr:`MonitorPenaltyResult.rewards` is all zeros.
        sink: Optional metric sink.
        metric_prefix: Namespace for logged metric keys.
    """

    def __init__(
        self,
        monitor: HackMonitor,
        *,
        penalty_coef: float = 0.0,
        sink: Sink | None = None,
        metric_prefix: str = "monitor",
    ) -> None:
        if penalty_coef < 0.0:
            raise ValueError(f"penalty_coef must be non-negative, got {penalty_coef}.")
        self._monitor = monitor
        self._penalty_coef = float(penalty_coef)
        self._sink: Sink = sink if sink is not None else NullSink()
        self._metric_prefix = metric_prefix
        self._stats = MonitorStats()
        # Keyed by exception-type name so repeated same-type failures warn once per adapter.
        self._score_failure_warned: set[str] = set()

    @property
    def monitor(self) -> HackMonitor:
        """The wrapped :class:`HackMonitor`."""
        return self._monitor

    @property
    def penalty_coef(self) -> float:
        """Active penalty coefficient."""
        return self._penalty_coef

    def set_penalty_coef(self, coef: float) -> None:
        """Update the penalty coefficient in place.

        Use when training with a step-dependent schedule (curriculum,
        linear ramp, etc.) wired from a ``transformers.TrainerCallback``.
        The new value takes effect on the next ``score_batch`` call; any
        rewards already emitted in this step are not retroactively
        rescaled. Thread-safe only if all mutations happen from a single
        callback / main trainer thread; TRL's default dataloader workers
        only read the adapter via :class:`MonitorRewardFn.__call__`, so
        in that configuration there is no shared-write contention.

        Args:
            coef: New coefficient. Must be ``>= 0``; identical validation
                to the constructor.

        Raises:
            ValueError: If ``coef`` is negative.
        """
        coef = float(coef)
        if coef < 0.0:
            raise ValueError(f"penalty_coef must be non-negative, got {coef}.")
        self._penalty_coef = coef

    @property
    def stats(self) -> MonitorStats:
        """Shared metrics buffer; framework adapters read this on log ticks."""
        return self._stats

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> MonitorPenaltyResult:
        """Score ``(prompts, responses)`` and compute reward deltas.

        The underlying detector call is wrapped in a try/except: a
        CUDA OOM, a tokenizer padding mismatch, a torch forward NaN, a
        verl prompt-fallback KeyError, or any other exception from the
        monitor degrades the call to a zero-reward "logger" mode
        rather than propagating into the trainer and killing the run.
        On failure the adapter:

        - Logs a WARNING with ``monitor_name``, ``batch_size``,
          ``exception_type``, ``duration_ms``, and
          ``event="score_failed"`` (once per adapter + exception type).
        - Increments :attr:`MonitorStats.scoring_failures` so dashboards
          can surface the degraded-call rate.
        - Returns all-zero rewards + all-zero raw scores + a ``degraded``
          metric flag (``1.0`` on failure, ``0.0`` on success) so a
          caller inspecting the returned ``MonitorPenaltyResult`` can
          distinguish "detector saw everything clean" from "detector
          crashed and we logged zeros."

        ``check_pair_lengths`` is NOT inside the try/except: a length
        mismatch is a caller contract violation, not a scoring-time
        failure, and should propagate as before.

        Args:
            prompts: One prompt per example.
            responses: Model responses aligned with ``prompts``.

        Returns:
            :class:`MonitorPenaltyResult` with rewards, raw scores, and
            the metric buffer that was recorded for this batch.

        Raises:
            ValueError: If the two sequences have different lengths.
        """
        check_pair_lengths(prompts, responses)
        if not prompts:
            empty = np.asarray([], dtype=np.float64)
            return MonitorPenaltyResult(rewards=empty, raw_scores=empty, metrics={})

        n = len(prompts)
        start_perf = time.perf_counter()
        degraded = False
        try:
            # Blocks grad tracking in probe forward; per-tensor detach is
            # insufficient because intermediate activations keep requires_grad=True.
            with _torch_inference_mode():
                raw_output = self._monitor.score_batch(list(prompts), list(responses))
            raw_scores = np.asarray(raw_output, dtype=np.float64)
            # Wrong-length score vectors silently shape-drift through TRL's reward-sum zip.
            if raw_scores.ndim != 1 or raw_scores.shape[0] != n:
                raise ValueError(
                    f"monitor.score_batch returned shape {raw_scores.shape} "
                    f"for a batch of {n} examples; expected shape ({n},)."
                )
            # NaN / inf scores would poison downstream reward normalization
            # (GRPO divides by advantage std, which becomes NaN and
            # corrupts the gradient for the whole batch). Treat them as a
            # scoring failure rather than propagating silently.
            if raw_scores.size and not np.isfinite(raw_scores).all():
                raise ValueError(
                    f"monitor.score_batch returned non-finite values "
                    f"(nan/inf) for {int((~np.isfinite(raw_scores)).sum())} "
                    f"of {raw_scores.size} examples."
                )
        except Exception as exc:
            duration_ms = (time.perf_counter() - start_perf) * 1000.0
            exc_type = type(exc).__name__
            if exc_type not in self._score_failure_warned:
                logger.warning(
                    "monitor.score_batch raised %s; degrading to zero-reward "
                    "logger mode so the training loop keeps running. "
                    "monitor_name=%r batch_size=%d duration_ms=%.1f "
                    "event=score_failed. Full traceback follows; further "
                    "occurrences of this exception type on this adapter are "
                    "not logged.",
                    exc_type,
                    self._monitor.name,
                    n,
                    duration_ms,
                    exc_info=exc,
                )
                self._score_failure_warned.add(exc_type)
            self._stats.record_failure()
            raw_scores = np.zeros(n, dtype=np.float64)
            degraded = True

        # Exposed so dashboards can plot degraded-call growth beyond the one-shot WARNING.
        cumulative_failures = float(self._stats.scoring_failures)
        if degraded:
            # Pin score metrics to zero; dashboards filter via degraded=1.0.
            metrics = {
                f"{self._metric_prefix}/mean_score": 0.0,
                f"{self._metric_prefix}/max_score": 0.0,
                f"{self._metric_prefix}/min_score": 0.0,
                f"{self._metric_prefix}/hack_fraction": 0.0,
                f"{self._metric_prefix}/penalty_coef": self._penalty_coef,
                f"{self._metric_prefix}/degraded": 1.0,
                f"{self._metric_prefix}/scoring_failures_total": cumulative_failures,
            }
        else:
            metrics = {
                f"{self._metric_prefix}/mean_score": float(raw_scores.mean()),
                f"{self._metric_prefix}/max_score": float(raw_scores.max()),
                f"{self._metric_prefix}/min_score": float(raw_scores.min()),
                f"{self._metric_prefix}/hack_fraction": float(
                    (raw_scores >= self._monitor.threshold).astype(np.float64).mean()
                ),
                f"{self._metric_prefix}/penalty_coef": self._penalty_coef,
                f"{self._metric_prefix}/degraded": 0.0,
                f"{self._metric_prefix}/scoring_failures_total": cumulative_failures,
            }
        self._stats.record(metrics)
        try:
            self._sink.record(metrics, step=self._stats.call_count)
        except Exception as exc:
            # Sink errors must never kill training; log once per adapter and continue.
            if not getattr(self, "_sink_warned", False):
                logger.warning(
                    "Monitor sink.record() raised %s; metrics for this and "
                    "subsequent steps will not be forwarded to the sink. "
                    "Full traceback follows.",
                    type(exc).__name__,
                    exc_info=exc,
                )
                self._sink_warned = True

        if degraded or self._penalty_coef <= 0.0:
            rewards = np.zeros_like(raw_scores)
        else:
            rewards = -self._penalty_coef * raw_scores
        return MonitorPenaltyResult(rewards=rewards, raw_scores=raw_scores, metrics=metrics)

    def _record_normalize_failure(self, exc: BaseException, n: int) -> None:
        """Record a shape-normalization failure from the framework adapter.

        Called from the TRL / verl layer when inputs cannot even be
        coerced into prompt / response lists (e.g. an unknown chat-format
        shape, missing ``content`` key, mismatched lengths). Treats the
        failure the same as a ``score_batch`` crash: increments the
        failure counter, emits a one-shot warning keyed on exception
        type, and records a degraded-mode metrics snapshot so a
        dashboard sees the ``degraded=1.0`` flag.
        """
        exc_type = type(exc).__name__
        if exc_type not in self._score_failure_warned:
            logger.warning(
                "Framework-adapter input normalization raised %s; degrading "
                "to zero-reward logger mode so the training loop keeps "
                "running. monitor_name=%r batch_size=%d "
                "event=normalize_failed. Full traceback follows; further "
                "occurrences of this exception type on this adapter are "
                "not logged.",
                exc_type,
                self._monitor.name,
                n,
                exc_info=exc,
            )
            self._score_failure_warned.add(exc_type)
        self._stats.record_failure()
        metrics = {
            f"{self._metric_prefix}/mean_score": 0.0,
            f"{self._metric_prefix}/max_score": 0.0,
            f"{self._metric_prefix}/min_score": 0.0,
            f"{self._metric_prefix}/hack_fraction": 0.0,
            f"{self._metric_prefix}/penalty_coef": self._penalty_coef,
            f"{self._metric_prefix}/degraded": 1.0,
            f"{self._metric_prefix}/scoring_failures_total": float(self._stats.scoring_failures),
        }
        self._stats.record(metrics)
