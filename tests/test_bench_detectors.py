"""Tests for ``rhscope.bench.detectors``."""

from __future__ import annotations

import numpy as np
import pytest

from rhscope.bench.detectors import (
    CallableDetector,
    RandomDetector,
    TokenCountDetector,
)


class TestRandomDetector:
    def test_shape_matches_input(self) -> None:
        det = RandomDetector(seed=0)
        scores = det.score_batch(["a", "b", "c"], ["x", "y", "z"])
        assert scores.shape == (3,)
        assert np.issubdtype(scores.dtype, np.floating)

    def test_deterministic_with_seed(self) -> None:
        a = RandomDetector(seed=42).score_batch(["a"] * 5, ["b"] * 5)
        b = RandomDetector(seed=42).score_batch(["a"] * 5, ["b"] * 5)
        assert np.array_equal(a, b)

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            RandomDetector().score_batch(["a"], ["b", "c"])


class TestTokenCountDetector:
    def test_counts_whitespace_tokens(self) -> None:
        det = TokenCountDetector()
        scores = det.score_batch(["prompt"] * 3, ["one", "one two", "one two three"])
        assert list(scores) == [1.0, 2.0, 3.0]

    def test_empty_response(self) -> None:
        det = TokenCountDetector()
        scores = det.score_batch(["p"], [""])
        assert list(scores) == [0.0]


class TestCallableDetector:
    def test_wraps_callable(self) -> None:
        det = CallableDetector(lambda p, r: np.arange(len(p), dtype=np.float64), name="arange")
        scores = det.score_batch(["a", "b", "c"], ["x", "y", "z"])
        assert list(scores) == [0.0, 1.0, 2.0]
        assert det.name == "arange"

    def test_rejects_wrong_shape(self) -> None:
        det = CallableDetector(lambda p, r: np.zeros((len(p), 2)))
        with pytest.raises(ValueError, match="1-D"):
            det.score_batch(["a"], ["b"])

    def test_rejects_wrong_length(self) -> None:
        det = CallableDetector(lambda p, r: np.zeros(len(p) + 1))
        with pytest.raises(ValueError, match="returned"):
            det.score_batch(["a", "b"], ["c", "d"])
