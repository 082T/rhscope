"""Tests for ``rhscope.training.layer_select``."""

from __future__ import annotations

import pytest

from rhscope.training.layer_select import candidate_layers


class TestCandidateLayers:
    @pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 12, 24, 32, 48, 80])
    def test_all_candidates_in_range(self, n: int) -> None:
        candidates = candidate_layers(n)
        assert candidates, "must return at least one candidate"
        for c in candidates:
            assert 1 <= c <= n

    def test_sorted_and_unique(self) -> None:
        candidates = candidate_layers(32)
        assert candidates == sorted(set(candidates))

    def test_large_model_has_up_to_five_candidates(self) -> None:
        # A 32-layer model yields: 10, 16, 21, 24, 32 - all distinct.
        assert len(candidate_layers(32)) == 5

    def test_tiny_model_degrades_gracefully(self) -> None:
        # 2-layer model: n/3=0 (dropped), n/2=1, 2n/3=1, 3n/4=1, n=2 → [1, 2]
        candidates = candidate_layers(2)
        assert candidates == [1, 2]

    def test_single_layer_model(self) -> None:
        # n/3=0 dropped, n/2=0 dropped, 2n/3=0 dropped, 3n/4=0 dropped, n=1 → [1]
        assert candidate_layers(1) == [1]

    def test_rejects_zero_or_negative(self) -> None:
        with pytest.raises(ValueError):
            candidate_layers(0)
        with pytest.raises(ValueError):
            candidate_layers(-5)
