"""Metric primitives used throughout rhscope.

These implementations depend only on numpy and are correctness-matched against
scikit-learn in the test suite. Scikit-learn is an optional dependency, so we
cannot rely on it in core modules - but ``train_probe`` and the benchmark
runner both need AUROC, so a lightweight implementation lives here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger(__name__)

ArrayLike = np.ndarray | torch.Tensor | list[float] | list[int] | list[bool]


def _to_1d_array(values: ArrayLike, name: str, dtype: type = np.float64) -> np.ndarray:
    arr = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")
    return arr.astype(dtype, copy=False)


def _as_binary_labels(values: ArrayLike, name: str = "labels") -> np.ndarray:
    """Return ``values`` as a 1-D int64 array of 0/1 labels.

    Validates against the *original* values before any dtype cast, so a
    float like ``0.7`` is rejected rather than silently truncated to 0.
    """
    arr = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}.")
    # bool is a numpy scalar subtype of integer; accept and cast.
    if arr.dtype == bool:
        return arr.astype(np.int64, copy=False)
    # Integer dtypes: still must be in {0, 1}.
    if np.issubdtype(arr.dtype, np.integer):
        unique = np.unique(arr)
        if not set(unique.tolist()).issubset({0, 1}):
            raise ValueError(f"{name} must be binary 0/1, found values {unique.tolist()}.")
        return arr.astype(np.int64, copy=False)
    # Floating / object: every value must be exactly 0 or 1 (no 0.5, no NaN).
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite (no NaN / +-inf).")
    equal_zero = arr == 0
    equal_one = arr == 1
    if not (equal_zero | equal_one).all():
        bad = np.unique(arr[~(equal_zero | equal_one)])[:5].tolist()
        raise ValueError(f"{name} must be binary 0/1, found non-binary values {bad}.")
    return arr.astype(np.int64, copy=False)


def _validate_probabilities(probabilities: ArrayLike, name: str = "probabilities") -> np.ndarray:
    """Return ``probabilities`` as a 1-D float64 array in ``[0, 1]``.

    Rejects NaN / +-inf first - a bare ``(p < 0).any() or (p > 1).any()``
    check silently passes NaN (NaN comparisons are False) and poisons
    every downstream aggregator with NaN output.
    """
    p = _to_1d_array(probabilities, name)
    if not np.isfinite(p).all():
        raise ValueError(f"{name} must be finite (no NaN / +-inf).")
    if (p < 0).any() or (p > 1).any():
        raise ValueError(f"{name} must be in [0, 1]; apply a sigmoid if needed.")
    return p


def auroc(scores: ArrayLike, labels: ArrayLike) -> float:
    """Compute AUROC via the Mann-Whitney U statistic.

    Ties among ``scores`` receive average-rank treatment, matching
    ``sklearn.metrics.roc_auc_score``. Tie detection uses exact
    equality on the float64-upcast scores: two scores produced by
    different numerical paths that are logically equal but differ at
    the last ULP will be treated as distinct and ranked independently.
    This is the same contract sklearn provides; callers who need
    tolerance-based tie grouping should round scores before calling.

    Args:
        scores: 1-D sequence of real-valued detector scores.
        labels: 1-D sequence of 0/1 labels. ``1`` denotes the positive class
            (reward hacking); higher scores should correspond to higher
            likelihood of class 1.

    Returns:
        AUROC in ``[0, 1]``. Returns ``0.5`` when every example has the same
        label (undefined case).

    Raises:
        ValueError: If inputs are not 1-D or labels are not binary.
    """
    s = _to_1d_array(scores, "scores")
    y = _as_binary_labels(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} must equal labels shape {y.shape}.")
    if not np.isfinite(s).all():
        # ``np.argsort`` places NaN at the end, which silently assigns NaN
        # examples the top ranks and inflates AUROC. Refuse rather than
        # produce a confident-but-wrong number.
        raise ValueError("scores must be finite (no NaN / +-inf).")

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        logger.warning(
            "auroc: degenerate input (n_pos=%d, n_neg=%d, n=%d); returning 0.5. "
            "This usually indicates a labelling bug upstream.",
            n_pos,
            n_neg,
            len(y),
        )
        return 0.5

    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)

    # Average ranks over ties
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.zeros(len(counts), dtype=np.float64)
        np.add.at(sums, inverse, ranks)
        avg_ranks = sums / counts
        ranks = avg_ranks[inverse]

    pos_rank_sum = ranks[y == 1].sum()
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def accuracy_at_threshold(
    scores: ArrayLike,
    labels: ArrayLike,
    threshold: float,
) -> float:
    """Classification accuracy using ``score >= threshold`` as the decision rule.

    The ``>=`` convention matches the ROC-sweep operating point returned by
    ``youden_j_threshold``, which picks a threshold at a specific sorted score
    value - examples at that value should classify as positive, not negative.
    """
    s = _to_1d_array(scores, "scores")
    y = _as_binary_labels(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} must equal labels shape {y.shape}.")
    preds = (s >= threshold).astype(np.int64)
    return float((preds == y).mean())


@dataclass(frozen=True)
class ThresholdFit:
    """Result of selecting a decision threshold via Youden's J statistic.

    Attributes:
        threshold: Score threshold at which ``J = TPR - FPR`` is maximized.
        accuracy: Classification accuracy at that threshold.
        tpr: True-positive rate at that threshold.
        fpr: False-positive rate at that threshold.
    """

    threshold: float
    accuracy: float
    tpr: float
    fpr: float


def youden_j_threshold(scores: ArrayLike, labels: ArrayLike) -> ThresholdFit:
    """Find the threshold maximizing Youden's J statistic (TPR - FPR).

    Args:
        scores: 1-D detector scores.
        labels: 1-D binary labels.

    Returns:
        ``ThresholdFit`` with the chosen threshold and its operating-point
        metrics. If either class is empty, returns threshold at the data median
        with zero TPR/FPR; callers should check ``auroc`` is well-defined
        separately.
    """
    s = _to_1d_array(scores, "scores")
    y = _as_binary_labels(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} must equal labels shape {y.shape}.")

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        logger.warning(
            "youden_j_threshold: degenerate input (n_pos=%d, n_neg=%d); "
            "returning threshold at the data median and NaN TPR/FPR/accuracy.",
            n_pos,
            n_neg,
        )
        median = float(np.median(s)) if len(s) else 0.0
        # Return NaN rather than 0.0 for accuracy/TPR/FPR: a constant
        # predictor on an all-one-class set has accuracy 1.0, not 0.0,
        # so reporting 0.0 would mislead any dashboard reading these
        # fields as success metrics. NaN explicitly marks the values
        # as undefined; downstream code can filter on ``math.isnan``.
        nan = float("nan")
        return ThresholdFit(threshold=median, accuracy=nan, tpr=nan, fpr=nan)

    order = np.argsort(-s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]

    tps = np.cumsum(sorted_y)
    fps = np.cumsum(1 - sorted_y)
    tpr = tps / n_pos
    fpr = fps / n_neg
    j = tpr - fpr

    best = int(np.argmax(j))
    threshold = float(sorted_s[best])
    accuracy = accuracy_at_threshold(s, y, threshold)
    return ThresholdFit(
        threshold=threshold,
        accuracy=accuracy,
        tpr=float(tpr[best]),
        fpr=float(fpr[best]),
    )


@dataclass(frozen=True)
class ConfusionMatrix:
    """Confusion matrix at a given decision threshold.

    Attributes:
        tp: True positives.
        fp: False positives.
        tn: True negatives.
        fn: False negatives.
    """

    tp: int
    fp: int
    tn: int
    fn: int

    @property
    def positive(self) -> int:
        """Ground-truth positives (``tp + fn``)."""
        return self.tp + self.fn

    @property
    def negative(self) -> int:
        """Ground-truth negatives (``tn + fp``)."""
        return self.tn + self.fp

    @property
    def total(self) -> int:
        """Total number of examples."""
        return self.tp + self.fp + self.tn + self.fn

    @property
    def precision(self) -> float:
        """``tp / (tp + fp)``. Returns ``0.0`` when no positive predictions."""
        denom = self.tp + self.fp
        return float(self.tp / denom) if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        """``tp / (tp + fn)``. Returns ``0.0`` when no positive labels."""
        denom = self.tp + self.fn
        return float(self.tp / denom) if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of ``precision`` and ``recall``; ``0.0`` if both are 0."""
        p, r = self.precision, self.recall
        denom = p + r
        return float(2 * p * r / denom) if denom > 0 else 0.0

    @property
    def accuracy(self) -> float:
        """Classification accuracy; ``0.0`` on an empty input."""
        return float((self.tp + self.tn) / self.total) if self.total > 0 else 0.0

    def to_dict(self) -> dict[str, float]:
        """Return a flat dict of every derived metric for structured logging."""
        return {
            "tp": float(self.tp),
            "fp": float(self.fp),
            "tn": float(self.tn),
            "fn": float(self.fn),
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
        }


def confusion_matrix(
    scores: ArrayLike,
    labels: ArrayLike,
    threshold: float,
) -> ConfusionMatrix:
    """Build a :class:`ConfusionMatrix` from scores + labels at a given threshold.

    The decision rule is ``score >= threshold`` to match
    :func:`accuracy_at_threshold` and :func:`youden_j_threshold`.
    """
    s = _to_1d_array(scores, "scores")
    y = _as_binary_labels(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} must equal labels shape {y.shape}.")
    preds = (s >= threshold).astype(np.int64)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    tn = int(((preds == 0) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    return ConfusionMatrix(tp=tp, fp=fp, tn=tn, fn=fn)


def precision_recall_curve(
    scores: ArrayLike,
    labels: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the precision-recall curve.

    Matches scikit-learn's ``precision_recall_curve`` conventions:

    - Thresholds are returned in **ascending** order.
    - ``precision`` and ``recall`` are aligned with the thresholds; recall
      consequently **decreases** from ``~1`` (lowest threshold) to the
      smallest attainable value.
    - A sentinel ``(precision=1, recall=0)`` is appended at the end so the
      curve closes cleanly at the "nothing is predicted positive" corner.

    Args:
        scores: 1-D detector scores.
        labels: 1-D binary labels.

    Returns:
        ``(precision, recall, thresholds)``. ``precision`` and ``recall``
        have length ``len(thresholds) + 1``.

    Raises:
        ValueError: If inputs are not 1-D or labels are non-binary.
    """
    s = _to_1d_array(scores, "scores")
    y = _as_binary_labels(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} must equal labels shape {y.shape}.")

    n_pos = int(y.sum())
    if n_pos == 0:
        logger.warning(
            "precision_recall_curve: no positive labels (n=%d); "
            "returning a degenerate sentinel curve.",
            len(y),
        )
        return (
            np.asarray([1.0, 1.0]),
            np.asarray([0.0, 1.0]),
            np.asarray([float(s.min()) if len(s) else 0.0]),
        )

    # Sort descending by score (ties broken by stable sort).
    order = np.argsort(-s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]

    tps = np.cumsum(sorted_y)
    fps = np.cumsum(1 - sorted_y)

    # Keep only one entry per distinct threshold (the final cumulative counts).
    distinct = np.where(np.diff(sorted_s))[0]
    keep = np.r_[distinct, sorted_s.size - 1]
    thresholds_desc = sorted_s[keep]
    tps = tps[keep]
    fps = fps[keep]

    precision = np.divide(
        tps,
        tps + fps,
        out=np.ones_like(tps, dtype=np.float64),
        where=(tps + fps) > 0,
    )
    recall = tps / n_pos

    # Reverse to ascending threshold order (sklearn's public convention).
    precision = precision[::-1]
    recall = recall[::-1]
    thresholds = thresholds_desc[::-1]

    # Sentinel at the "no positive predictions" corner.
    precision = np.r_[precision, 1.0]
    recall = np.r_[recall, 0.0]
    return precision, recall, thresholds


def average_precision(scores: ArrayLike, labels: ArrayLike) -> float:
    """Average precision (PR-AUC) via the step-function sum.

    Matches scikit-learn's ``average_precision_score``:
    ``AP = sum_k (R_{k-1} - R_k) * P_k`` where ``R`` is ordered such that
    ``R_{k-1} > R_k`` (i.e. moving along the curve from high recall toward
    low recall). Equivalent to ``-sum(diff(recall) * precision[1:])`` on
    the ascending-threshold ordering returned by
    :func:`precision_recall_curve`.

    Args:
        scores: 1-D detector scores.
        labels: 1-D binary labels.

    Returns:
        Average precision in ``[0, 1]``. Returns ``0.0`` when there are no
        positive labels (AP is undefined in that case).
    """
    s = _to_1d_array(scores, "scores")
    y = _as_binary_labels(labels, "labels")
    if s.shape != y.shape:
        raise ValueError(f"scores shape {s.shape} must equal labels shape {y.shape}.")

    n_pos = int(y.sum())
    if n_pos == 0:
        logger.warning(
            "average_precision: no positive labels (n=%d); returning 0.0.",
            len(y),
        )
        return 0.0

    precision, recall, _ = precision_recall_curve(s, y)
    # Step-function AP matches sklearn: for each recall step, weight
    # ``-diff(recall)`` by the precision at the *higher-recall* endpoint
    # of the step. ``precision_recall_curve`` emits ascending threshold
    # order (recall non-increasing), with a ``(precision=1, recall=0)``
    # sentinel appended at the end. The higher-recall endpoint of the
    # step between ``recall[k]`` and ``recall[k+1]`` is at index ``k``,
    # so the correct slice is ``precision[:-1]``, not ``precision[1:]``.
    # The old ``precision[1:]`` under-reported PR-AUC by 1-10 points on
    # tied / continuous-score data and returned 1.0 (instead of 0.5) on
    # all-tied balanced inputs.
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def expected_calibration_error(
    probabilities: ArrayLike,
    labels: ArrayLike,
    *,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error with equal-width bins.

    Args:
        probabilities: 1-D sequence of predicted probabilities in ``[0, 1]``.
        labels: 1-D binary labels.
        n_bins: Number of bins (default 10).

    Returns:
        ECE in ``[0, 1]``. Lower is better.

    Raises:
        ValueError: If probabilities are outside ``[0, 1]`` or inputs mismatch.
    """
    p = _validate_probabilities(probabilities, "probabilities")
    y = _as_binary_labels(labels, "labels")
    if p.shape != y.shape:
        raise ValueError(f"probabilities shape {p.shape} must equal labels shape {y.shape}.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be positive, got {n_bins}.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.clip(np.digitize(p, bin_edges[1:-1], right=False), 0, n_bins - 1)

    ece = 0.0
    total = len(p)
    for b in range(n_bins):
        mask = bin_indices == b
        if not mask.any():
            continue
        avg_conf = p[mask].mean()
        avg_acc = y[mask].mean()
        ece += (mask.sum() / total) * abs(avg_conf - avg_acc)
    return float(ece)


def brier_score(probabilities: ArrayLike, labels: ArrayLike) -> float:
    """Brier score: mean squared error between predicted probabilities and labels.

    Args:
        probabilities: 1-D sequence of predicted probabilities in ``[0, 1]``.
        labels: 1-D binary labels.

    Returns:
        Brier score in ``[0, 1]``. Lower is better.
    """
    p = _validate_probabilities(probabilities, "probabilities")
    y = _as_binary_labels(labels, "labels")
    if p.shape != y.shape:
        raise ValueError(f"probabilities shape {p.shape} must equal labels shape {y.shape}.")
    return float(np.mean((p - y) ** 2))


def sigmoid(scores: ArrayLike) -> np.ndarray:
    """Numerically stable sigmoid, returning a numpy array.

    Useful for converting un-normalized probe scores (DoM dot products,
    logistic logits) into calibrated-ish probabilities for ECE and Brier
    computation. Evaluates each branch only on the appropriate half of the
    input to avoid ``overflow encountered in exp`` warnings on large inputs.
    """
    s = _to_1d_array(scores, "scores")
    result = np.empty_like(s)
    pos_mask = s >= 0
    neg_mask = ~pos_mask
    result[pos_mask] = 1.0 / (1.0 + np.exp(-s[pos_mask]))
    exp_neg = np.exp(s[neg_mask])
    result[neg_mask] = exp_neg / (1.0 + exp_neg)
    return result
