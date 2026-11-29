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
