"""Tests for ``rhscope.metrics``."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from rhscope.metrics import (
    accuracy_at_threshold,
    auroc,
    brier_score,
    expected_calibration_error,
    sigmoid,
    youden_j_threshold,
)


class TestAUROC:
    def test_perfect_separation_gives_1(self) -> None:
        scores = [0.0, 0.1, 0.9, 1.0]
        labels = [0, 0, 1, 1]
        assert auroc(scores, labels) == pytest.approx(1.0)

    def test_inverse_separation_gives_0(self) -> None:
        scores = [1.0, 0.9, 0.1, 0.0]
        labels = [0, 0, 1, 1]
        assert auroc(scores, labels) == pytest.approx(0.0)

    def test_random_scores_near_0_5(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.random(500)
        labels = rng.integers(0, 2, size=500)
        result = auroc(scores, labels)
        assert 0.4 < result < 0.6

    def test_single_class_returns_0_5(self) -> None:
        assert auroc([0.1, 0.2, 0.3], [1, 1, 1]) == 0.5
        assert auroc([0.1, 0.2, 0.3], [0, 0, 0]) == 0.5

    def test_handles_ties(self) -> None:
        scores = [0.5, 0.5, 0.5, 0.5]
        labels = [1, 0, 1, 0]
        assert auroc(scores, labels) == pytest.approx(0.5)

    def test_float32_upcast_ties_still_detected(self) -> None:
        """Float32 scores upcast to float64 by ``_to_1d_array`` must
        still produce bit-identical equal values, so the tie-averaging
        branch fires and AUROC matches the all-tied baseline.

        Regression pin for the documented contract: tie detection is
        exact-equality on float64; a float32 → float64 upcast is
        lossless so logical ties survive.
        """
        scores = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)
        labels = [1, 0, 1, 0]
        # Exact 0.5 on float32 upcasts to exact 0.5 on float64;
        # tie-averaging treats all four as rank 2.5 and AUROC=0.5.
        assert auroc(scores, labels) == pytest.approx(0.5)

    def test_accepts_torch_tensors(self) -> None:
        s = torch.tensor([0.0, 0.5, 1.0, 1.5])
        y = torch.tensor([0, 0, 1, 1])
        assert auroc(s, y) == pytest.approx(1.0)

    def test_rejects_multidim(self) -> None:
        with pytest.raises(ValueError, match="1-dimensional"):
            auroc(np.ones((2, 2)), np.array([0, 1]))

    def test_rejects_nonbinary_labels(self) -> None:
        with pytest.raises(ValueError, match="binary"):
            auroc([0.1, 0.2, 0.3], [0, 1, 2])

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            auroc([0.1, 0.2], [0, 1, 0])

    def test_rejects_float_labels_that_would_truncate(self) -> None:
        """Regression: float labels like 0.7 must not silently cast to 0.

        Previously ``_validate_labels`` cast to int64 *before* checking
        the value set, so ``[0.7, 1.0]`` passed the binary check as
        ``[0, 1]`` and returned a confident-but-wrong AUROC.
        """
        with pytest.raises(ValueError, match="binary"):
            auroc([1.0, 2.0], [0.7, 1.0])

    def test_rejects_nan_labels(self) -> None:
        with pytest.raises(ValueError, match=r"finite|binary"):
            auroc([1.0, 2.0], [float("nan"), 1.0])

    def test_matches_sklearn_on_random_data(self) -> None:
        sklearn = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(7)
        for _ in range(5):
            scores = rng.standard_normal(200)
            labels = rng.integers(0, 2, size=200)
            if len(np.unique(labels)) < 2:
                continue
            expected = sklearn.roc_auc_score(labels, scores)
            assert auroc(scores, labels) == pytest.approx(expected, abs=1e-9)


class TestAccuracyAtThreshold:
    def test_zero_threshold_perfect(self) -> None:
        scores = [-1.0, -0.5, 0.5, 1.0]
        labels = [0, 0, 1, 1]
        assert accuracy_at_threshold(scores, labels, threshold=0.0) == 1.0

    def test_wrong_threshold(self) -> None:
        scores = [-1.0, -0.5, 0.5, 1.0]
        labels = [0, 0, 1, 1]
        # Threshold above all scores => everything predicted 0
        assert accuracy_at_threshold(scores, labels, threshold=10.0) == 0.5


class TestYoudenJ:
    def test_perfect_separation_finds_gap(self) -> None:
        scores = np.array([-1.0, -0.5, 0.5, 1.0])
        labels = np.array([0, 0, 1, 1])
        fit = youden_j_threshold(scores, labels)
        assert fit.tpr == 1.0
        assert fit.fpr == 0.0
        assert fit.accuracy == 1.0

    def test_degenerate_single_class(self) -> None:
        """Regression: a degenerate single-class input used to return
        ``accuracy=tpr=fpr=0.0``, which a dashboard would misread as
        "the probe is completely broken" even though the real situation
        is "undefined - no negative class to compare against". NaN
        explicitly marks the values as undefined.
        """
        import math

        fit = youden_j_threshold([0.1, 0.2, 0.3], [1, 1, 1])
        assert math.isnan(fit.tpr)
        assert math.isnan(fit.fpr)
        assert math.isnan(fit.accuracy)
        # Threshold is still well-defined (data median).
        assert fit.threshold == pytest.approx(0.2)


class TestECE:
    def test_perfectly_calibrated_zero_ece(self) -> None:
        # 100 examples, confidence 0.3, 30% positive => perfect calibration in bin 3
        rng = np.random.default_rng(0)
        probs = np.full(100, 0.3)
        labels = rng.permutation(np.array([1] * 30 + [0] * 70))
        result = expected_calibration_error(probs, labels, n_bins=10)
        assert result < 0.05

    def test_overconfident_wrong_high_ece(self) -> None:
        probs = np.full(100, 0.95)
        labels = np.zeros(100, dtype=int)
        result = expected_calibration_error(probs, labels)
        assert result == pytest.approx(0.95, abs=1e-6)

    def test_rejects_probs_out_of_range(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            expected_calibration_error([0.5, 1.5], [0, 1])

    def test_rejects_bad_n_bins(self) -> None:
        with pytest.raises(ValueError, match="n_bins"):
            expected_calibration_error([0.5], [1], n_bins=0)

    def test_rejects_nan_probabilities(self) -> None:
        """Regression: NaN probs used to pass the ``(p < 0) or (p > 1)``
        check (NaN comparisons are False) and silently poison the output.
        """
        with pytest.raises(ValueError, match="finite"):
            expected_calibration_error([float("nan"), 0.5], [1, 0])


class TestBrier:
    def test_zero_score_for_perfect_predictions(self) -> None:
        probs = [0.0, 1.0, 0.0, 1.0]
        labels = [0, 1, 0, 1]
        assert brier_score(probs, labels) == 0.0

    def test_high_score_for_wrong_predictions(self) -> None:
        probs = [1.0, 0.0, 1.0, 0.0]
        labels = [0, 1, 0, 1]
        assert brier_score(probs, labels) == 1.0

    def test_half_for_coin_flip(self) -> None:
        probs = [0.5] * 100
        labels = [0, 1] * 50
        assert brier_score(probs, labels) == pytest.approx(0.25)

    def test_rejects_nan_probabilities(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            brier_score([float("nan"), 0.5], [1, 0])

    def test_rejects_probs_out_of_range(self) -> None:
        """Regression: brier_score had no range check at all; a value of
        2.0 was silently accepted and produced a wrong number."""
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            brier_score([2.0, 0.5], [1, 0])


class TestSigmoid:
    def test_zero_gives_half(self) -> None:
        assert sigmoid([0.0])[0] == pytest.approx(0.5)

    def test_large_positive_gives_near_one(self) -> None:
        assert sigmoid([100.0])[0] == pytest.approx(1.0)

    def test_large_negative_gives_near_zero(self) -> None:
        assert sigmoid([-100.0])[0] == pytest.approx(0.0)

    def test_stable_for_very_negative_inputs(self) -> None:
        # Numerically stable implementation must not overflow
        result = sigmoid([-1000.0, -500.0, 0.0, 500.0, 1000.0])
        assert not np.isnan(result).any()
        assert not np.isinf(result).any()
