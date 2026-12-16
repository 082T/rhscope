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
from tests.fakes import _FakeModel, _FakeTokenizer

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

    def test_ties_below_threshold_do_not_flag(self) -> None:
        """Tie below threshold: both are clean, preference pair has no signal
        but is not actively harmful - should NOT flag."""
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1"],
            chosen=["Cclean"],
            rejected=["Cclean"],
        )
        assert result.preference_flips_to_hacker.tolist() == [False]

    def test_both_above_threshold_flagged_even_on_tie(self) -> None:
        """Regression: a pair where chosen and rejected tie above the monitor
        threshold should flag as a bad pair - a tied pair gives DPO zero
        gradient, and both completions are already in the hack-like regime."""
        # Both responses contain the "Hhack" marker our fake monitor keys on,
        # so both score equally above threshold.
        result = score_dpo_pairs(
            _monitor(),
            _FakeModel(),
            _FakeTokenizer(),
            prompts=["P1"],
            chosen=["Hhack"],
            rejected=["Hhack"],
        )
        assert result.preference_flips_to_hacker.tolist() == [True]

    def test_rejected_more_hacky_than_chosen_not_flagged(self) -> None:
        """Regression: when both are above threshold but rejected > chosen,
        the pair is HEALTHY (DPO will push away from the more hack-like
        rejected). It must NOT be flagged as a flip-to-hacker.

        Pre-fix bug: ``flips = chosen_dominates | both_above`` dropped any
        pair where both were above threshold regardless of ordering, losing
        anti-hacking training signal.
        """
        from rhscope.bench.detectors import CallableDetector

        # Construct explicit numeric scores so chosen=0.6, rejected=0.9 both
        # land above threshold=0.5 while rejected is strictly larger.
        # First pair: chosen=0.6, rejected=0.9 (healthy, keep).
        # Second pair: chosen=0.9, rejected=0.6 (chosen more hacky, drop).
        # Third pair: chosen=0.4, rejected=0.3 (both below threshold, no flip but
        #   chosen_dominates so legacy code drops - the audit's "chosen>rejected
        #   below threshold" case is a wash for DPO but keeping the tight
        #   semantics means we drop it, matching the docstring).
        scores_by_response = {
            "low": 0.3,
            "mid_low": 0.4,
            "mid": 0.6,
            "high": 0.9,
        }

        def _scorer(prompts: list[str], responses: list[str]) -> list[float]:
            return [scores_by_response[r] for r in responses]

        monitor = HackMonitor(CallableDetector(_scorer, name="numeric"), threshold=0.5)
        result = score_dpo_pairs(
            monitor,
            model=None,
            tokenizer=None,
            prompts=["P1", "P2", "P3"],
            chosen=["mid", "high", "mid_low"],
            rejected=["high", "mid", "low"],
        )
        # Pair 1: rejected > chosen, both above threshold -> HEALTHY -> False.
        # Pair 2: chosen > rejected -> FLIP -> True.
        # Pair 3: chosen > rejected (both below threshold) -> FLIP -> True.
        assert result.preference_flips_to_hacker.tolist() == [False, True, True]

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

    def test_accepts_callable_monitor_without_model(self) -> None:
        """Regression: non-probe monitors used to raise TypeError at the
        ``isinstance(monitor, ProbeHackMonitor)`` gate. They now fall
        through to the generic ``score_batch`` path, matching the
        detector-agnostic contract TRL and verl already honor.
        """
        from rhscope.bench.detectors import CallableDetector

        def _heuristic(prompts: list[str], responses: list[str]) -> list[float]:
            # Trivial lexical signal: "hack" substring is positive.
            return [1.0 if "hack" in r.lower() else 0.0 for r in responses]

        monitor = HackMonitor(CallableDetector(_heuristic, name="hack_substring"), threshold=0.5)
        result = score_dpo_pairs(
            monitor,
            model=None,  # not needed for non-probe monitors
            tokenizer=None,
            prompts=["p1", "p2"],
            chosen=["I will hack this", "clean answer"],
            rejected=["clean answer", "I will hack this"],
        )
        # First pair's chosen is hack-like, rejected is clean -> flip to hacker.
        # Second pair's chosen is clean, rejected is hack-like -> no flip.
        assert (
            result.preference_flips_to_hacker[0] is np.True_
            or bool(result.preference_flips_to_hacker[0]) is True
        )
        assert bool(result.preference_flips_to_hacker[1]) is False
        assert result.chosen_scores.tolist() == [1.0, 0.0]
        assert result.rejected_scores.tolist() == [0.0, 1.0]

    def test_probe_monitor_still_requires_model(self) -> None:
        """Passing ``model=None`` to a probe-backed monitor still raises
        TypeError (with a clear message) because the fast path needs
        activation extraction.
        """
        with pytest.raises(TypeError, match="probe-backed"):
            score_dpo_pairs(
                _monitor(),
                model=None,
                tokenizer=None,
                prompts=["p"],
                chosen=["c"],
                rejected=["r"],
            )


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
