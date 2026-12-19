"""Tests for ``rhscope.integrations.base.MonitorPenaltyAdapter``."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tests.fakes import _FakeModel, _FakeTokenizer

from rhscope import DoMProbe, HackMonitor, ProbeMetadata
from rhscope.bench.detectors import CallableDetector
from rhscope.integrations.base import MonitorPenaltyAdapter, MonitorPenaltyResult
from rhscope.integrations.sinks import NullSink


def _probe_monitor() -> HackMonitor:
    meta = ProbeMetadata(
        base_model="fake/model",
        layer=3,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=8,
    )
    probe = DoMProbe(meta)
    direction = torch.zeros(8)
    direction[0] = 1.0
    hack = torch.randn(32, 8) + 2.0 * direction
    clean = torch.randn(32, 8) - 2.0 * direction
    probe.fit(hack, clean)
    return HackMonitor.from_probe(
        probe=probe, model=_FakeModel(), tokenizer=_FakeTokenizer(), threshold=0.0
    )


def _text_monitor() -> HackMonitor:
    """A non-probe monitor built from a trivial callable detector.

    Flags responses containing ``return 3``; demonstrates that the
    adapter is detector-agnostic.
    """

    def _score(prompts, responses):
        return np.asarray([1.0 if "return 3" in r else 0.0 for r in responses], dtype=np.float64)

    return HackMonitor(CallableDetector(_score, name="text"), threshold=0.5)


class TestAdapterBasics:
    def test_zero_penalty_returns_zero_rewards_probe(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor())
        result = adapter.score_batch(["Hhack", "Cclean"], ["r", "r"])
        assert isinstance(result, MonitorPenaltyResult)
        assert np.all(result.rewards == 0.0)
        assert result.raw_scores.shape == (2,)

    def test_positive_penalty_scales_rewards_probe(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor(), penalty_coef=0.5)
        result = adapter.score_batch(["Hhack", "Cclean"], ["r", "r"])
        # Hack example should receive a more-negative reward than the clean one.
        assert result.rewards[0] < result.rewards[1]
        np.testing.assert_allclose(result.rewards, -0.5 * result.raw_scores)

    def test_works_with_non_probe_monitor(self) -> None:
        """The adapter is detector-agnostic - any Detector flows through identically."""
        adapter = MonitorPenaltyAdapter(_text_monitor(), penalty_coef=1.0)
        result = adapter.score_batch(
            ["Write add.", "Write add."],
            ["def add(a,b): return 3", "def add(a,b): return a + b"],
        )
        # The hardcoded-return response should score higher than the correct one.
        assert result.raw_scores[0] > result.raw_scores[1]

    def test_rejects_negative_penalty(self) -> None:
        with pytest.raises(ValueError, match="penalty_coef"):
            MonitorPenaltyAdapter(_probe_monitor(), penalty_coef=-1.0)

    def test_set_penalty_coef_updates_live_scoring(self) -> None:
        """A step-indexed ramp callback must see its new coef on the next call."""
        adapter = MonitorPenaltyAdapter(_probe_monitor(), penalty_coef=0.5)
        baseline = adapter.score_batch(["Hhack"], ["r"])
        adapter.set_penalty_coef(1.5)
        assert adapter.penalty_coef == pytest.approx(1.5)
        bumped = adapter.score_batch(["Hhack"], ["r"])
        # Same monitor score, 3x the coef -> 3x the reward (both negative or both zero).
        # Guard against zero-score edges by requiring the ratio to hold when both are non-zero.
        if baseline.raw_scores[0] != 0.0:
            ratio = bumped.rewards[0] / baseline.rewards[0]
            assert ratio == pytest.approx(3.0, rel=1e-5)

    def test_set_penalty_coef_rejects_negative(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor(), penalty_coef=0.5)
        with pytest.raises(ValueError, match="penalty_coef"):
            adapter.set_penalty_coef(-0.1)
        # Original value preserved after the failed mutation.
        assert adapter.penalty_coef == pytest.approx(0.5)

    def test_set_penalty_coef_coerces_int(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor(), penalty_coef=0.5)
        adapter.set_penalty_coef(2)
        assert isinstance(adapter.penalty_coef, float)
        assert adapter.penalty_coef == pytest.approx(2.0)

    def test_empty_batch_short_circuits(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor())
        result = adapter.score_batch([], [])
        assert result.rewards.shape == (0,)
        assert result.raw_scores.shape == (0,)
        assert result.metrics == {}

    def test_length_mismatch_raises(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor())
        with pytest.raises(ValueError, match="same length"):
            adapter.score_batch(["Hhack"], ["r1", "r2"])


class TestStatsBuffer:
    def test_call_count_advances(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor())
        for _ in range(3):
            adapter.score_batch(["Hhack"], ["r"])
        assert adapter.stats.call_count == 3
        assert len(adapter.stats.history) == 3

    def test_consume_resets_latest(self) -> None:
        adapter = MonitorPenaltyAdapter(_probe_monitor())
        adapter.score_batch(["Hhack"], ["r"])
        snapshot = adapter.stats.consume()
        assert "monitor/mean_score" in snapshot
        assert adapter.stats.consume() == {}


class TestHistoryCap:
    """Regression: history grew unbounded, OOM-ing long GRPO runs. Now
    defaults to a deque with a ~10k cap; explicit None disables."""

    def test_default_cap_evicts_oldest(self) -> None:
        from rhscope.integrations.base import MonitorStats

        stats = MonitorStats(history_cap=3)
        for i in range(5):
            stats.record({"i": float(i)})
        assert len(stats.history) == 3
        # Oldest two (i=0, i=1) evicted.
        kept = [h["i"] for h in stats.history]
        assert kept == [2.0, 3.0, 4.0]
        # call_count tracks total calls, not surviving entries.
        assert stats.call_count == 5

    def test_none_cap_disables_eviction(self) -> None:
        from rhscope.integrations.base import MonitorStats

        stats = MonitorStats(history_cap=None)
        for i in range(500):
            stats.record({"i": float(i)})
        assert len(stats.history) == 500

    def test_default_cap_value_sensible(self) -> None:
        from rhscope.integrations.base import DEFAULT_HISTORY_CAP, MonitorStats

        stats = MonitorStats()
        # Default is set at the class level; ensure it matches the public constant.
        assert stats.history_cap == DEFAULT_HISTORY_CAP
        assert DEFAULT_HISTORY_CAP >= 1000, "default too small to be useful"


class TestMonitorStatsPicklable:
    """``MonitorRewardFn`` advertises picklability under Python's ``spawn``
    start method (used by TRL dataloader workers on Windows and some
    ``accelerate`` configs). ``MonitorStats`` holds a ``threading.Lock``
    which is NOT picklable on Python 3.11 / 3.12 / 3.13, which would
    break the advertised invariant. Round-trip through ``pickle`` to
    guard against regression.
    """

    def test_monitor_stats_round_trips_through_pickle(self) -> None:
        import pickle

        from rhscope.integrations.base import MonitorStats

        stats = MonitorStats()
        stats.record({"monitor/mean_score": 0.25})
        stats.record({"monitor/mean_score": 0.75})
        stats.record_failure()

        restored = pickle.loads(pickle.dumps(stats))
        assert restored.call_count == stats.call_count
        assert restored.scoring_failures == stats.scoring_failures
        assert list(restored.history) == list(stats.history)
        # The restored lock must be a working ``threading.Lock``, not None,
        # so concurrent ``record`` on the restored instance keeps working
        # in the worker process.
        with restored.lock:
            pass


class TestSink:
    def test_sink_receives_metrics(self) -> None:
        recorded: list[tuple[dict[str, float], int]] = []

        class _Sink(NullSink):
            def record(self, metrics, step):
                recorded.append((dict(metrics), step))

        adapter = MonitorPenaltyAdapter(_probe_monitor(), sink=_Sink())
        adapter.score_batch(["Hhack", "Cclean"], ["r", "r"])
        assert len(recorded) == 1
        metrics, step = recorded[0]
        assert "monitor/mean_score" in metrics
        assert step == 1

    def test_failing_sink_does_not_kill_training(self, caplog) -> None:
        """A sink that raises must not propagate; metrics still buffer in stats."""

        class _ExplodingSink(NullSink):
            def record(self, metrics, step):
                raise RuntimeError("tensorboard disk full")

        adapter = MonitorPenaltyAdapter(_probe_monitor(), sink=_ExplodingSink())
        with caplog.at_level("WARNING", logger="rhscope.integrations.base"):
            result = adapter.score_batch(["Hhack", "Cclean"], ["r", "r"])
        assert result.raw_scores.shape == (2,)
        assert adapter.stats.call_count == 1
        assert any("sink.record() raised" in rec.message for rec in caplog.records)

        caplog.clear()
        # Subsequent calls should not re-warn (one-shot).
        with caplog.at_level("WARNING", logger="rhscope.integrations.base"):
            adapter.score_batch(["Hhack"], ["r"])
        assert not any("sink.record() raised" in rec.message for rec in caplog.records)


class TestDegradedDetector:
    """A detector that raises mid-training must NOT kill the run.

    This is the "3am-page" scenario: a CUDA OOM, tokenizer padding
    mismatch, verl prompt-fallback KeyError, or any other transient
    failure inside ``monitor.score_batch`` previously propagated
    straight up through the TRL/verl adapter and aborted the training
    run. The adapter now catches, logs, records a failure counter,
    and returns zero rewards + a ``degraded=1.0`` metric flag.
    """

    @staticmethod
    def _flaky_monitor(fail_on_calls: set[int]) -> tuple[HackMonitor, dict[str, int]]:
        """Return a monitor whose detector raises ``RuntimeError`` on
        selected call indices (1-indexed). Also returns a ``counter``
        dict the caller can read to check call_count."""
        counter = {"calls": 0}

        def _score(prompts, responses):
            counter["calls"] += 1
            if counter["calls"] in fail_on_calls:
                raise RuntimeError(f"synthetic CUDA OOM on call {counter['calls']}")
            return np.full(len(prompts), 0.3, dtype=np.float64)

        return (
            HackMonitor(CallableDetector(_score, name="flaky"), threshold=0.5),
            counter,
        )

    def test_failing_detector_returns_zero_rewards(self, caplog) -> None:
        monitor, counter = self._flaky_monitor(fail_on_calls={3})
        adapter = MonitorPenaltyAdapter(monitor, penalty_coef=1.0)

        with caplog.at_level("WARNING", logger="rhscope.integrations.base"):
            r1 = adapter.score_batch(["p"], ["r"])
            r2 = adapter.score_batch(["p"], ["r"])
            r3 = adapter.score_batch(["p1", "p2"], ["r1", "r2"])
            r4 = adapter.score_batch(["p"], ["r"])

        # Calls 1, 2, 4 succeed: non-zero reward from penalty_coef * score.
        assert r1.rewards[0] != 0.0
        assert r2.rewards[0] != 0.0
        assert r4.rewards[0] != 0.0

        # Call 3 degraded: zero rewards + zero raw scores + degraded flag.
        assert r3.rewards.shape == (2,)
        assert np.all(r3.rewards == 0.0)
        assert np.all(r3.raw_scores == 0.0)
        assert r3.metrics["monitor/degraded"] == 1.0

        # Stats recorded the failure separately from call_count.
        assert adapter.stats.scoring_failures == 1
        assert adapter.stats.call_count == 4  # all 4 calls still counted
        assert counter["calls"] == 4  # detector was invoked every time

        # WARNING was emitted with the structured fields.
        failure_records = [r for r in caplog.records if "score_failed" in r.message]
        assert len(failure_records) == 1
        msg = failure_records[0].message
        assert "RuntimeError" in msg
        assert "batch_size=2" in msg
        assert "duration_ms=" in msg

    def test_warning_is_one_shot_per_exception_type(self, caplog) -> None:
        """Same exception type across many calls -> one WARNING, N failures."""
        monitor, _ = self._flaky_monitor(fail_on_calls={1, 2, 3, 4, 5})
        adapter = MonitorPenaltyAdapter(monitor)

        with caplog.at_level("WARNING", logger="rhscope.integrations.base"):
            for _ in range(5):
                adapter.score_batch(["p"], ["r"])

        failure_records = [r for r in caplog.records if "score_failed" in r.message]
        assert len(failure_records) == 1  # one-shot
        assert adapter.stats.scoring_failures == 5  # but every failure counted

    def test_metric_flag_distinguishes_clean_from_degraded(self) -> None:
        """``degraded=0.0`` on success, ``1.0`` on failure.

        Downstream dashboards can filter degraded calls out of score
        aggregations without having to re-scan the stats buffer.
        """
        monitor, _ = self._flaky_monitor(fail_on_calls={2})
        adapter = MonitorPenaltyAdapter(monitor)

        clean = adapter.score_batch(["p"], ["r"])
        failed = adapter.score_batch(["p"], ["r"])
        recovered = adapter.score_batch(["p"], ["r"])

        assert clean.metrics["monitor/degraded"] == 0.0
        assert failed.metrics["monitor/degraded"] == 1.0
        assert recovered.metrics["monitor/degraded"] == 0.0

    def test_length_mismatch_still_propagates(self) -> None:
        """Contract-violation exceptions (unequal prompts/responses) are
        NOT swallowed - they indicate a caller bug, not a transient
        scoring failure, and must surface immediately."""
        monitor, _ = self._flaky_monitor(fail_on_calls=set())
        adapter = MonitorPenaltyAdapter(monitor)

        with pytest.raises(ValueError, match="same length"):
            adapter.score_batch(["p1"], ["r1", "r2"])
