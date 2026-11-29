"""Tests for ``rhscope.integrations.base.MonitorPenaltyAdapter``."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tests.test_integrations_trl import _FakeModel, _FakeTokenizer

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
