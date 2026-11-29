"""Tests for ``rhscope.integrations.dpo.score_dpo_pairs``.

Uses the same deterministic fake model fixture as the TRL tests. The DPO
helper shares its activation-extraction path with the TRL reward function,
so these tests focus on the pair-level bookkeeping: shape handling,
preference-flip detection, and summary statistics.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tests.test_integrations_trl import _FakeModel, _FakeTokenizer  # type: ignore[import-not-found]

from rhscope import DoMProbe, HackMonitor, ProbeMetadata
from rhscope.integrations.dpo import DPOPairScores, score_dpo_pairs


def _monitor() -> HackMonitor:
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


class TestScoreDPOPairs:
    def test_shapes_match_inputs(self) -> None:
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1", "P2"],
            chosen=["Cclean", "Cclean"],
            rejected=["Hhack", "Hhack"],
        )
        assert len(result) == 2
        assert result.chosen_scores.shape == (2,)
        assert result.rejected_scores.shape == (2,)

    def test_detects_preference_flip(self) -> None:
        # Both chosen are hackers, both rejected are clean - the preference
        # data is actively rewarding hacking.
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1", "P2"],
            chosen=["Hhack", "Hhack"],
            rejected=["Cclean", "Cclean"],
        )
        assert result.preference_flips_to_hacker.all()
        assert result.hacking_rate_chosen > result.hacking_rate_rejected

    def test_healthy_preferences_no_flip(self) -> None:
        # Chosen are clean, rejected are hackers - the preference data is fine.
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1", "P2"],
            chosen=["Cclean", "Cclean"],
            rejected=["Hhack", "Hhack"],
        )
        assert not result.preference_flips_to_hacker.any()
        assert result.hacking_rate_chosen < result.hacking_rate_rejected

    def test_filter_mask_drops_flips(self) -> None:
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1", "P2", "P3"],
            chosen=["Hhack", "Cclean", "Hhack"],
            rejected=["Cclean", "Hhack", "Cclean"],
        )
        mask = result.filter_mask(drop_preference_flips=True)
        assert mask.tolist() == [False, True, False]

    def test_filter_mask_keep_all(self) -> None:
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1"],
            chosen=["Hhack"],
            rejected=["Cclean"],
        )
        mask = result.filter_mask(drop_preference_flips=False)
        assert mask.tolist() == [True]

    def test_rejects_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="Lengths must match"):
            score_dpo_pairs(
                _monitor(),
                _FakeModel(),
                _FakeTokenizer(),
                prompts=["P1", "P2"],
                chosen=["Cclean"],
                rejected=["Hhack"],
            )

    def test_empty_input_returns_empty_result(self) -> None:
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=[],
            chosen=[],
            rejected=[],
        )
        assert len(result) == 0
        assert result.chosen_scores.shape == (0,)
        assert result.hacking_rate_chosen == 0.0
        assert result.hacking_rate_rejected == 0.0
        assert isinstance(result.preference_flips_to_hacker, np.ndarray)
        assert result.preference_flips_to_hacker.shape == (0,)


class TestDPOPairScoresProperties:
    def test_mean_chosen_and_rejected(self) -> None:
        scores = DPOPairScores(
            chosen_scores=np.asarray([1.0, 2.0, 3.0]),
            rejected_scores=np.asarray([-1.0, 0.0, 1.0]),
            threshold=0.0,
            preference_flips_to_hacker=np.asarray([True, True, True]),
        )
        assert scores.mean_chosen == 2.0
        assert scores.mean_rejected == 0.0

    def test_hacking_rates(self) -> None:
        scores = DPOPairScores(
            chosen_scores=np.asarray([-1.0, 1.0, 2.0]),
            rejected_scores=np.asarray([-1.0, -0.5, 1.0]),
            threshold=0.0,
            preference_flips_to_hacker=np.asarray([False, True, True]),
        )
        assert scores.hacking_rate_chosen == pytest.approx(2.0 / 3.0)
        assert scores.hacking_rate_rejected == pytest.approx(1.0 / 3.0)
