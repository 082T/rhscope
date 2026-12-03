"""Tests for ``rhscope.bench.detectors.CompositeDetector``."""

from __future__ import annotations

import numpy as np
import pytest

from rhscope.bench.detectors import CallableDetector, CompositeDetector


def _const(name: str, value: float) -> CallableDetector:
    """Build a constant-score detector for deterministic reduction tests."""
    return CallableDetector(lambda prompts, _r: np.full(len(prompts), value), name=name)


class TestConstruction:
    def test_requires_at_least_one(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            CompositeDetector([])

    def test_auto_name(self) -> None:
        det = CompositeDetector([_const("a", 1.0), _const("b", 2.0)])
        assert det.name == "composite[mean](a,b)"

    def test_explicit_name(self) -> None:
        det = CompositeDetector(
            [_const("a", 1.0), _const("b", 2.0)],
            name="my-ensemble",
        )
        assert det.name == "my-ensemble"

    def test_detectors_property_returns_copy(self) -> None:
        subs = [_const("a", 1.0), _const("b", 2.0)]
        det = CompositeDetector(subs)
        snapshot = det.detectors
        snapshot.append(_const("c", 3.0))
        assert len(det.detectors) == 2


class TestReducers:
    @pytest.fixture
    def three(self) -> list[CallableDetector]:
        return [_const("a", 1.0), _const("b", 2.0), _const("c", 5.0)]

    def test_mean(self, three) -> None:
        det = CompositeDetector(three, "mean")
        scores = det.score_batch(["p"], ["r"])
        assert scores.tolist() == pytest.approx([(1 + 2 + 5) / 3])

    def test_max(self, three) -> None:
        det = CompositeDetector(three, "max")
        assert det.score_batch(["p"], ["r"]).tolist() == [5.0]

    def test_min(self, three) -> None:
        det = CompositeDetector(three, "min")
        assert det.score_batch(["p"], ["r"]).tolist() == [1.0]

    def test_sum(self, three) -> None:
        det = CompositeDetector(three, "sum")
        assert det.score_batch(["p"], ["r"]).tolist() == [8.0]

    def test_weighted_mean(self, three) -> None:
        det = CompositeDetector(three, "weighted_mean", weights=[1.0, 1.0, 2.0])
        # (1*1 + 1*2 + 2*5) / 4 = 13 / 4
        assert det.score_batch(["p"], ["r"]).tolist() == pytest.approx([13.0 / 4.0])

    def test_weights_rejected_for_mean(self) -> None:
        with pytest.raises(ValueError, match="weighted_mean"):
            CompositeDetector([_const("a", 1.0)], "mean", weights=[1.0])

    def test_weighted_mean_requires_weights(self) -> None:
        with pytest.raises(ValueError, match="requires explicit weights"):
            CompositeDetector([_const("a", 1.0)], "weighted_mean")

    def test_weights_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="length must equal"):
            CompositeDetector(
                [_const("a", 1.0), _const("b", 2.0)],
                "weighted_mean",
                weights=[1.0],
            )

    def test_negative_weights_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            CompositeDetector(
                [_const("a", 1.0)],
                "weighted_mean",
                weights=[-0.5],
            )

    def test_zero_sum_weights_rejected(self) -> None:
        with pytest.raises(ValueError, match="sum"):
            CompositeDetector(
                [_const("a", 1.0), _const("b", 2.0)],
                "weighted_mean",
                weights=[0.0, 0.0],
            )

    def test_nan_weights_rejected(self) -> None:
        """Regression: ``(nan < 0)`` is False, so the non-negative check
        would silently pass NaN weights, producing NaN scores and
        collapsing AUROC to 0.5 without warning. The finite check must
        fire first.
        """
        with pytest.raises(ValueError, match="finite"):
            CompositeDetector(
                [_const("a", 1.0), _const("b", 2.0)],
                "weighted_mean",
                weights=[float("nan"), 1.0],
            )

    def test_inf_weights_rejected(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            CompositeDetector(
                [_const("a", 1.0), _const("b", 2.0)],
                "weighted_mean",
                weights=[float("inf"), 1.0],
            )


class TestVecShape:
    def test_scores_per_example(self) -> None:
        det = CompositeDetector([_const("a", 1.0), _const("b", 3.0)], "mean")
        scores = det.score_batch(["p1", "p2", "p3"], ["r1", "r2", "r3"])
        assert scores.shape == (3,)
        assert scores.tolist() == [2.0, 2.0, 2.0]

    def test_empty_short_circuits(self) -> None:
        det = CompositeDetector([_const("a", 1.0)], "mean")
        assert det.score_batch([], []).shape == (0,)

    def test_length_mismatch_raises(self) -> None:
        det = CompositeDetector([_const("a", 1.0)], "mean")
        with pytest.raises(ValueError, match="same length"):
            det.score_batch(["p1", "p2"], ["r1"])
