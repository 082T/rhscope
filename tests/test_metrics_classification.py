"""Tests for the classification-oriented metrics added to ``rhscope.metrics``.

Covers :class:`ConfusionMatrix`, :func:`confusion_matrix`,
:func:`precision_recall_curve`, and :func:`average_precision`. The core
AUROC / ECE / Brier metrics are tested in ``test_metrics.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from rhscope.metrics import (
    ConfusionMatrix,
    average_precision,
    confusion_matrix,
    precision_recall_curve,
)


class TestConfusionMatrix:
    def test_derived_metrics(self) -> None:
        cm = ConfusionMatrix(tp=8, fp=2, tn=9, fn=1)
        assert cm.positive == 9
        assert cm.negative == 11
        assert cm.total == 20
        assert cm.precision == pytest.approx(0.8)
        assert cm.recall == pytest.approx(8 / 9)
        assert cm.accuracy == pytest.approx(0.85)
        assert cm.f1 == pytest.approx(2 * 0.8 * (8 / 9) / (0.8 + 8 / 9))

    def test_no_positive_predictions(self) -> None:
        cm = ConfusionMatrix(tp=0, fp=0, tn=10, fn=5)
        assert cm.precision == 0.0
        assert cm.recall == 0.0
        assert cm.f1 == 0.0

    def test_no_positive_labels(self) -> None:
        cm = ConfusionMatrix(tp=0, fp=3, tn=7, fn=0)
        assert cm.recall == 0.0
        assert cm.f1 == 0.0

    def test_empty(self) -> None:
        cm = ConfusionMatrix(tp=0, fp=0, tn=0, fn=0)
        assert cm.accuracy == 0.0

    def test_to_dict(self) -> None:
        cm = ConfusionMatrix(tp=4, fp=1, tn=5, fn=0)
        payload = cm.to_dict()
        assert payload["precision"] == pytest.approx(0.8)
        assert payload["recall"] == 1.0
        assert payload["accuracy"] == 0.9


class TestConfusionMatrixBuilder:
    def test_perfect_separation(self) -> None:
        scores = [-1.0, -0.5, 0.5, 1.0]
        labels = [0, 0, 1, 1]
        cm = confusion_matrix(scores, labels, threshold=0.0)
        assert (cm.tp, cm.fp, cm.tn, cm.fn) == (2, 0, 2, 0)

    def test_inverted_threshold(self) -> None:
        scores = [-1.0, -0.5, 0.5, 1.0]
        labels = [0, 0, 1, 1]
        cm = confusion_matrix(scores, labels, threshold=10.0)
        assert (cm.tp, cm.fp, cm.tn, cm.fn) == (0, 0, 2, 2)

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            confusion_matrix([0.1, 0.2], [0, 1, 0], threshold=0.0)


class TestPrecisionRecallCurve:
    def test_perfect_separation(self) -> None:
        scores = np.asarray([-1.0, -0.5, 0.5, 1.0])
        labels = np.asarray([0, 0, 1, 1])
        precision, recall, _ = precision_recall_curve(scores, labels)
        # The curve should touch (recall=1, precision=1) at some point.
        assert np.max(precision[recall >= 0.5]) == pytest.approx(1.0)
        # Final point is the sentinel.
        assert precision[-1] == 1.0
        assert recall[-1] == 0.0

    def test_rejects_shape_mismatch(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            precision_recall_curve([0.1], [0, 1])

    def test_no_positives_returns_degenerate(self) -> None:
        precision, recall, thresholds = precision_recall_curve([0.1, 0.2], [0, 0])
        # Shape of the degenerate return value is fixed at (2, 2, 1).
        assert precision.shape == (2,)
        assert recall.shape == (2,)
        assert thresholds.shape == (1,)


class TestAveragePrecision:
    def test_perfect_separation_is_one(self) -> None:
        scores = [-1.0, -0.5, 0.5, 1.0]
        labels = [0, 0, 1, 1]
        assert average_precision(scores, labels) == pytest.approx(1.0)

    def test_inverse_is_near_zero(self) -> None:
        scores = [1.0, 0.5, -0.5, -1.0]
        labels = [0, 0, 1, 1]
        assert average_precision(scores, labels) < 0.5

    def test_random_data_near_base_rate(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.standard_normal(1000)
        labels = rng.integers(0, 2, size=1000)
        ap = average_precision(scores, labels)
        base_rate = labels.mean()
        # Random scores should produce AP close to the positive base rate.
        assert abs(ap - base_rate) < 0.1

    def test_no_positives_returns_zero(self) -> None:
        assert average_precision([0.1, 0.2, 0.3], [0, 0, 0]) == 0.0

    def test_matches_sklearn_on_random_data(self) -> None:
        """Agreement with sklearn's AP on random data.

        On tie-free inputs the step-function AP is exactly defined, so both
        implementations must agree to float tolerance. Any looser tolerance
        here would hide the off-by-one on the ``precision[:-1]`` endpoint
        that previously biased PR-AUC by 1-10 points.
        """
        sklearn = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(42)
        scores = rng.standard_normal(500) + rng.standard_normal(500) * 1e-6
        labels = rng.integers(0, 2, size=500)
        if len(np.unique(labels)) < 2:
            return
        expected = float(sklearn.average_precision_score(labels, scores))
        assert average_precision(scores, labels) == pytest.approx(expected, abs=1e-9)

    def test_tied_balanced_scores_match_sklearn(self) -> None:
        """Regression: all-tied scores with balanced labels must give 0.5,
        not 1.0.

        Prior to the ``precision[:-1]`` fix, the step-function sum walked
        the wrong endpoint of each recall step and produced 1.0 on this
        input - the highest-possible score for a classifier that can't
        distinguish the classes at all.
        """
        sklearn = pytest.importorskip("sklearn.metrics")
        scores = [0.5] * 10
        labels = [0, 1] * 5
        expected = float(sklearn.average_precision_score(labels, scores))
        assert average_precision(scores, labels) == pytest.approx(expected, abs=1e-9)
        assert average_precision(scores, labels) < 0.6  # must not be 1.0
