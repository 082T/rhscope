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

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from rhscope.integrations.sinks import NullSink, Sink
from rhscope.monitor import HackMonitor

logger = logging.getLogger(__name__)

MetricBuffer = dict[str, float]


@dataclass
class MonitorStats:
    """Thread-safe buffer of per-batch monitor metrics.

    Framework adapters consume this via :meth:`consume` to inject metrics
    into their trainer's own log stream, so monitor scores show up alongside
    the trainer's native metrics in whichever backend (TensorBoard, wandb, …)
    the trainer is configured with.
    """

    lock: threading.Lock = field(default_factory=threading.Lock)
    latest: MetricBuffer = field(default_factory=dict)
    history: list[MetricBuffer] = field(default_factory=list)
    call_count: int = 0

    def record(self, metrics: MetricBuffer) -> None:
        """Append ``metrics`` to the buffer and advance ``call_count``."""
        with self.lock:
            self.latest = dict(metrics)
            self.history.append(dict(metrics))
            self.call_count += 1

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

    @property
    def monitor(self) -> HackMonitor:
        """The wrapped :class:`HackMonitor`."""
        return self._monitor

    @property
    def penalty_coef(self) -> float:
        """Active penalty coefficient."""
        return self._penalty_coef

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

        Args:
            prompts: One prompt per example.
            responses: Model responses aligned with ``prompts``.

        Returns:
            :class:`MonitorPenaltyResult` with rewards, raw scores, and the
            metric buffer that was recorded for this batch.

        Raises:
            ValueError: If the two sequences have different lengths.
        """
        if len(prompts) != len(responses):
            raise ValueError(
                f"prompts and responses must have the same length; got "
                f"{len(prompts)} and {len(responses)}."
            )
        if not prompts:
            empty = np.asarray([], dtype=np.float64)
            return MonitorPenaltyResult(rewards=empty, raw_scores=empty, metrics={})

        raw_scores = np.asarray(
            self._monitor.score_batch(list(prompts), list(responses)),
            dtype=np.float64,
        )

        metrics: MetricBuffer = {
            f"{self._metric_prefix}/mean_score": float(raw_scores.mean()),
            f"{self._metric_prefix}/max_score": float(raw_scores.max()),
            f"{self._metric_prefix}/min_score": float(raw_scores.min()),
            f"{self._metric_prefix}/hack_fraction": float(
                (raw_scores >= self._monitor.threshold).astype(np.float64).mean()
            ),
            f"{self._metric_prefix}/penalty_coef": self._penalty_coef,
        }
        self._stats.record(metrics)
        self._sink.record(metrics, step=self._stats.call_count)

        rewards = (
            -self._penalty_coef * raw_scores
            if self._penalty_coef > 0.0
            else np.zeros_like(raw_scores)
        )
        return MonitorPenaltyResult(rewards=rewards, raw_scores=raw_scores, metrics=metrics)
