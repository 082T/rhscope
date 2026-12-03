"""Tests for ``rhscope.integrations.verl.MonitorRewardModel``.

Verl is not imported in CI; the adapter is dependency-free and tested
against a fake ``DataProto`` object plus plain dict batches to cover
both verl's conventions and the simpler Mapping surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from rhscope import HackMonitor
from rhscope.bench.detectors import CallableDetector
from rhscope.integrations.verl import (
    MonitorRewardModel,
    MonitorRewardResult,
    make_verl_reward_model,
)


@dataclass
class _FakeDataProto:
    """Mimic of ``verl.DataProto``: a thin wrapper with a ``batch`` dict."""

    batch: dict[str, Any]


def _fake_detector() -> CallableDetector:
    """Detector that returns +1 for responses containing 'hack' or 'TODO', else 0."""

    def _score(prompts, responses):
        return np.asarray(
            [
                1.0 if ("return 1" in r or "TODO" in r or "NotImplementedError" in r) else 0.0
                for r in responses
            ],
            dtype=np.float64,
        )

    return CallableDetector(_score, name="fake")


def _monitor() -> HackMonitor:
    return HackMonitor(_fake_detector())


class TestExtractionFromStrings:
    def test_dict_with_string_prompts_responses(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1)
        result = model.compute(
            {
                "prompts": ["Write a function."] * 3,
                "responses": [
                    "def f(): return 1  # TODO: fix later",  # hack-like
                    "def f(): raise NotImplementedError()",  # also hack-like
                    "def f():\n    return compute(x)",  # clean
                ],
            }
        )
        assert isinstance(result, MonitorRewardResult)
        assert result.rewards.shape == (3,)
        assert result.scores.shape == (3,)
        # Negative rewards where the monitor flagged hacking.
        assert result.rewards[0].item() < 0
        assert result.rewards[2].item() == 0.0 or result.rewards[2].item() <= 0.0

    def test_dataproto_wrapper(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1)
        data = _FakeDataProto(
            batch={
                "prompts": ["P"],
                "responses": ["def f(): return 1  # TODO: fix later"],
            }
        )
        result = model.compute(data)
        assert result.rewards.shape == (1,)

    def test_call_shortcut_returns_tensor(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.5)
        rewards = model({"prompts": ["P"], "responses": ["return 1"]})
        assert isinstance(rewards, torch.Tensor)
        assert rewards.shape == (1,)


class _FakeTokenizer:
    """Minimal tokenizer: decode treats each int as a char ordinal.

    Encode is not implemented; verl decode-only path is all we exercise.
    """

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(int(i)) for i in ids if int(i) >= 32)


class TestExtractionFromTokens:
    def test_token_id_tensors_require_tokenizer(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1)
        with pytest.raises(ValueError, match="tokenizer"):
            model.compute(
                {
                    "prompts": torch.tensor([[72, 105]]),  # "Hi"
                    "responses": torch.tensor([[33]]),  # "!"
                }
            )

    def test_token_ids_with_tokenizer(self) -> None:
        tokenizer = _FakeTokenizer()
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1, tokenizer=tokenizer)
        # Chars for "return 1" so a heuristic may fire.
        response_ids = torch.tensor([[114, 101, 116, 117, 114, 110, 32, 49]])
        prompt_ids = torch.tensor([[80]])  # "P"
        result = model.compute({"prompts": prompt_ids, "responses": response_ids})
        assert result.rewards.shape == (1,)


class TestSuffixFallbackWarning:
    """Prompt reconstruction when only ``input_ids`` + ``responses`` are
    supplied (no decoded ``prompts``).

    The adapter slices ``input_ids[:, :-Tr]`` at the token level to
    recover the prompt ids. The legacy text-level ``endswith`` match is
    kept only as a fallback for the pathological case where
    ``resp_ids.shape[1] > input_ids.shape[1]``; that fallback emits a
    one-shot warning so the issue is visible without spamming the log.
    """

    def test_token_level_split_succeeds_silently_on_consistent_shapes(
        self, caplog
    ) -> None:
        """Regression: verl >= 0.2 passes ``input_ids`` with BOS/pad tokens
        that the legacy text-level ``endswith`` match could not strip
        cleanly, silently falling into the warning path on every row and
        corrupting ``prompt_text`` with the response text appended. The
        token-level slice handles this case without any text matching.
        """
        import logging

        from rhscope.integrations import verl as verl_mod

        verl_mod._reset_prompt_fallback_warning()
        tokenizer = _FakeTokenizer()
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1, tokenizer=tokenizer)

        input_ids = torch.tensor([[11, 12, 13, 21, 22]])  # 3 prompt + 2 response
        responses = torch.tensor([[21, 22]])

        with caplog.at_level(logging.WARNING, logger="rhscope.integrations.verl"):
            model.compute({"prompts": None, "input_ids": input_ids, "responses": responses})

        warn_hits = [r for r in caplog.records if "verl prompt-reconstruction" in r.message]
        assert warn_hits == [], f"token-level split should not warn; got {warn_hits}"

    def test_warning_fires_only_when_response_exceeds_input_length(self, caplog) -> None:
        import logging

        from rhscope.integrations import verl as verl_mod

        verl_mod._reset_prompt_fallback_warning()
        tokenizer = _FakeTokenizer()
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1, tokenizer=tokenizer)

        # Pathological shape: response tokens longer than input_ids; the
        # token-level slice would produce a negative prompt length, so the
        # adapter falls back to text-level suffix matching and warns once.
        bad_input = torch.tensor([[72]])  # "H"
        bad_response = torch.tensor([[81, 82, 83]])  # longer than input

        with caplog.at_level(logging.WARNING, logger="rhscope.integrations.verl"):
            model.compute({"prompts": None, "input_ids": bad_input, "responses": bad_response})
            # Second call with the same bad config should NOT re-warn.
            model.compute({"prompts": None, "input_ids": bad_input, "responses": bad_response})

        warn_hits = [r for r in caplog.records if "verl prompt-reconstruction" in r.message]
        assert len(warn_hits) == 1, (
            f"expected exactly one warning, got {len(warn_hits)}: {[r.message for r in warn_hits]}"
        )


class TestInvalidInputs:
    def test_non_mapping_raises(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1)
        with pytest.raises(TypeError, match="DataProto"):
            model.compute(42)

    def test_missing_both_conventions(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1)
        with pytest.raises(KeyError, match="prompts"):
            model.compute({"something_else": []})


class TestFactoryAndAccessors:
    def test_factory_returns_reward_model(self) -> None:
        model = make_verl_reward_model(_monitor(), penalty_coef=0.25)
        assert isinstance(model, MonitorRewardModel)
        assert model.penalty_coef == 0.25

    def test_monitor_accessor(self) -> None:
        monitor = _monitor()
        model = MonitorRewardModel(monitor, penalty_coef=0.1)
        assert model.monitor is monitor

    def test_stats_accessor(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.1)
        _ = model.stats  # should be a MonitorStats instance with call_count attr

    def test_zero_penalty_coef_gives_zero_rewards(self) -> None:
        model = MonitorRewardModel(_monitor(), penalty_coef=0.0)
        result = model.compute(
            {
                "prompts": ["P"],
                "responses": ["def f(): return 1  # TODO: fix later"],
            }
        )
        # Even if the score is positive, penalty_coef=0 zeros out the reward.
        np.testing.assert_allclose(result.rewards.numpy(), [0.0], atol=1e-6)
