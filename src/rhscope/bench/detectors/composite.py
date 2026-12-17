"""Composite + callable detector wrappers: ensemble and ad-hoc adapter."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from rhscope._validation import check_pair_lengths
from rhscope.bench.detectors.base import Detector

Reducer = Literal["mean", "max", "min", "sum", "weighted_mean"]
"""Supported reducers for :class:`CompositeDetector`.

- ``"mean"``: equal-weight average.
- ``"max"`` / ``"min"``: element-wise max / min (strict aggregator / veto).
- ``"sum"``: raw sum; useful when each sub-detector's scale is already
  calibrated.
- ``"weighted_mean"``: ``sum(w_i * s_i) / sum(w_i)`` - requires ``weights``.
"""


class CompositeDetector(Detector):
    """Ensemble multiple :class:`Detector` instances into one.

    All sub-detectors are called on the same ``(prompts, responses)`` batch
    and their outputs are reduced element-wise into a single score vector.
    Common use cases:

    - Probe + LLM-judge fusion: ``CompositeDetector([probe_det, judge_det], "mean")``.
    - Veto ensemble: ``CompositeDetector([probe, rule], "max")`` - any sub-detector
      firing flags the response.
    - Weighted combination: pass ``weights=[1.0, 0.3]`` with
      ``reducer="weighted_mean"``.

    The composite does **not** rescale its inputs. Sub-detectors with wildly
    different output scales should be normalized (e.g. sigmoid) before being
    composed - otherwise one detector dominates the reduction.

    Attributes:
        detectors: Sub-detectors, scored in order.
        reducer: Reduction strategy.
        weights: Per-detector weights for ``reducer="weighted_mean"``; otherwise
            unused.
    """

    def __init__(
        self,
        detectors: Sequence[Detector],
        reducer: Reducer = "mean",
        *,
        weights: Sequence[float] | None = None,
        name: str | None = None,
    ) -> None:
        if not detectors:
            raise ValueError("CompositeDetector requires at least one sub-detector.")
        self._detectors = list(detectors)
        self._reducer = reducer
        self._weights = self._validate_weights(weights, len(self._detectors), reducer)
        self.name = name if name is not None else self._auto_name()

    @staticmethod
    def _validate_weights(
        weights: Sequence[float] | None,
        n_detectors: int,
        reducer: Reducer,
    ) -> np.ndarray | None:
        if reducer != "weighted_mean":
            if weights is not None:
                raise ValueError(
                    f"weights are only used for reducer='weighted_mean'; "
                    f"got {len(weights)} weights with reducer={reducer!r}."
                )
            return None
        if weights is None:
            raise ValueError("reducer='weighted_mean' requires explicit weights.")
        arr = np.asarray(weights, dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != n_detectors:
            raise ValueError(
                f"weights length must equal detector count; got {arr.shape[0]} "
                f"weights for {n_detectors} detectors."
            )
        # Reject non-finite values BEFORE the non-negative check, because
        # ``(nan < 0)`` is ``False`` and ``(nan < 0).any()`` would silently
        # pass NaN weights, which later produce NaN scores and collapse
        # AUROC to 0.5 without warning.
        if not np.isfinite(arr).all():
            raise ValueError(f"weights must be finite (no NaN / +-inf); got {arr.tolist()}.")
        if (arr < 0).any():
            bad = arr[arr < 0].tolist()
            raise ValueError(f"weights must be non-negative; got negative values {bad}.")
        if arr.sum() == 0:
            raise ValueError(f"weights must sum to a positive value; got {arr.tolist()} (sum=0.0).")
        return arr

    def _auto_name(self) -> str:
        parts = ",".join(d.name for d in self._detectors)
        return f"composite[{self._reducer}]({parts})"

    @property
    def detectors(self) -> list[Detector]:
        """Sub-detectors, in the order they are scored and reduced."""
        return list(self._detectors)

    @property
    def reducer(self) -> Reducer:
        """Reduction strategy used across sub-detector scores."""
        return self._reducer

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Score ``(prompts, responses)`` with every sub-detector and reduce."""
        check_pair_lengths(prompts, responses)
        if not prompts:
            return np.asarray([], dtype=np.float64)

        per_detector = np.stack(
            [
                np.asarray(d.score_batch(prompts, responses), dtype=np.float64)
                for d in self._detectors
            ]
        )  # shape: (n_detectors, n_examples)

        if self._reducer == "mean":
            return np.asarray(per_detector.mean(axis=0), dtype=np.float64)
        if self._reducer == "max":
            return np.asarray(per_detector.max(axis=0), dtype=np.float64)
        if self._reducer == "min":
            return np.asarray(per_detector.min(axis=0), dtype=np.float64)
        if self._reducer == "sum":
            return np.asarray(per_detector.sum(axis=0), dtype=np.float64)
        if self._reducer == "weighted_mean":
            assert self._weights is not None
            weighted = (per_detector.T * self._weights).T
            return np.asarray(weighted.sum(axis=0) / self._weights.sum(), dtype=np.float64)
        raise ValueError(f"Unknown reducer {self._reducer!r}.")  # pragma: no cover


class CallableDetector(Detector):
    """Adapter wrapping a plain callable as a ``Detector``.

    Useful for ad-hoc experiments or for scoring with external services during
    an evaluation sweep.
    """

    def __init__(
        self,
        fn: Any,
        *,
        name: str = "callable",
    ) -> None:
        self._fn = fn
        self.name = name

    def score_batch(
        self,
        prompts: Sequence[str],
        responses: Sequence[str],
    ) -> np.ndarray:
        """Forward to the wrapped callable and validate its output shape."""
        out = self._fn(list(prompts), list(responses))
        arr = np.asarray(out, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"Callable detector must return 1-D scores; got shape {arr.shape}.")
        if arr.shape[0] != len(prompts):
            raise ValueError(
                f"Callable detector returned {arr.shape[0]} scores for {len(prompts)} inputs."
            )
        return arr
