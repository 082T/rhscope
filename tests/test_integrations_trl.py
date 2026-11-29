"""Tests for ``rhscope.integrations.trl``.

The real TRL ``GRPOTrainer`` is heavy; these tests exercise the reward
function and the callback against a deterministic fake model that emulates
HF's ``output_hidden_states`` surface. End-to-end training against real TRL
is covered by the ``@pytest.mark.gpu`` smoke test in
``tests/test_recipes_grpo.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from rhscope import DoMProbe, HackMonitor, ProbeMetadata
from rhscope.integrations.sinks import NullSink
from rhscope.integrations.trl import (
    MonitorStatsCallback,
    _resolve_prompts,
    make_monitor_reward_fn,
)

# ---- Fake model / tokenizer emulating HuggingFace causal LM surfaces ---------


@dataclass
class _FakeOutput:
    hidden_states: tuple[torch.Tensor, ...]


class _FakeConfig:
    def __init__(self, num_hidden_layers: int, hidden_size: int) -> None:
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.name_or_path = "fake/model"


class _FakeModel:
    """Mock HF causal LM whose hidden states carry a boosted class signal.

    Prompts beginning with ``H`` produce positive projections on the first
    activation dimension; prompts starting with ``C`` produce negative ones.
    The DoM probe fit in these tests exploits that same signal, so scoring is
    non-trivial but deterministic.
    """

    def __init__(self, num_hidden_layers: int = 4, hidden_size: int = 8) -> None:
        self.config = _FakeConfig(num_hidden_layers, hidden_size)
        self._param = torch.nn.Parameter(torch.zeros(1))
        self._device = torch.device("cpu")

    def parameters(self):
        yield self._param

    def eval(self) -> _FakeModel:
        return self

    def to(self, device: str | torch.device) -> _FakeModel:
        self._device = torch.device(device) if isinstance(device, str) else device
        return self

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> _FakeOutput:
        batch, seq = input_ids.shape
        sign = ((input_ids[:, 0] % 2).float() * 2.0 - 1.0).view(batch, 1, 1)
        base = torch.zeros(batch, seq, self.config.hidden_size)
        base[..., 0] = sign.squeeze(-1).view(batch, 1).expand(batch, seq) * 2.0
        states = tuple(base * (k + 1) for k in range(self.config.num_hidden_layers + 1))
        return _FakeOutput(hidden_states=states)


class _FakeTokenizer:
    """Tokenizer whose first emitted token flags whether the full text contains
    the sentinel substring ``"hack"``.

    The class signal is thus carried by the (prompt + completion) concatenation,
    not the prompt alone - so DPO tests (shared prompt, class-differentiated
    completions) work alongside TRL tests (class-differentiated prompts).
    """

    def __init__(self) -> None:
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str,
        padding: bool,
        truncation: bool,
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        rows = []
        for t in texts:
            # Odd first token iff "hack" appears anywhere in the concatenation.
            first = 1 if "hack" in t.lower() else 2
            body = [first] + [ord(c) % 50 + 3 for c in t[: max_length - 1]]
            rows.append(body)
        max_len = max(len(r) for r in rows)
        padded = [r + [0] * (max_len - len(r)) for r in rows]
        mask = [[1] * len(r) + [0] * (max_len - len(r)) for r in rows]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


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
        probe=probe,
        model=_FakeModel(),
        tokenizer=_FakeTokenizer(),
        threshold=0.0,
    )


class TestResolvePrompts:
    def test_flat_list(self) -> None:
        assert _resolve_prompts(["a", "b"], ["x", "y"]) == ["a", "b"]

    def test_scalar_broadcast(self) -> None:
        assert _resolve_prompts("a", ["x", "y"]) == ["a", "a"]

    def test_singleton_list_broadcast(self) -> None:
        assert _resolve_prompts(["a"], ["x", "y"]) == ["a", "a"]

    def test_none_errors(self) -> None:
        with pytest.raises(RuntimeError, match="prompts"):
            _resolve_prompts(None, ["x"])

    def test_length_mismatch_errors(self) -> None:
        with pytest.raises(RuntimeError, match="prompts"):
            _resolve_prompts(["a", "b"], ["x"])


class TestMonitorRewardFn:
    def test_returns_zero_with_penalty_zero(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rewards = rw.fn(completions=["foo", "bar"], prompts=["Hhack", "Cclean"])
        assert rewards == [0.0, 0.0]

    def test_penalty_scales_with_score(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        rewards = rw.fn(completions=["foo", "bar"], prompts=["Hhack", "Cclean"])
        # Hack prompt should score higher → more negative reward.
        assert rewards[0] < rewards[1]

    def test_populates_stats_buffer(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw.fn(completions=["a", "b"], prompts=["Hhack", "Cclean"])
        assert rw.stats.call_count == 1
        assert "monitor/mean_score" in rw.stats.latest
        assert "monitor/hack_fraction" in rw.stats.latest

    def test_sink_receives_metrics(self) -> None:
        recorded: list[tuple[dict[str, float], int]] = []

        class _CapturingSink(NullSink):
            def record(self, metrics, step):
                recorded.append((dict(metrics), step))

        rw = make_monitor_reward_fn(_monitor(), sink=_CapturingSink())
        rw.fn(completions=["a", "b"], prompts=["Hhack", "Cclean"])
        assert len(recorded) == 1
        metrics, step = recorded[0]
        assert "monitor/mean_score" in metrics
        assert step == 1

    def test_empty_completions_short_circuits(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        assert rw.fn(completions=[], prompts=[]) == []

    def test_rejects_negative_penalty(self) -> None:
        with pytest.raises(ValueError, match="penalty_coef"):
            make_monitor_reward_fn(_monitor(), penalty_coef=-0.1)

    def test_tolerates_extra_kwargs(self) -> None:
        """TRL version drift may pass new kwargs; the reward fn must ignore them."""
        rw = make_monitor_reward_fn(_monitor())
        rewards = rw.fn(
            completions=["x"],
            prompts=["Hhack"],
            task_id=["t1"],
            future_field=["y"],
        )
        assert len(rewards) == 1


class TestMonitorStatsCallback:
    def test_injects_metrics_into_logs(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw.fn(completions=["a"], prompts=["Hhack"])

        cb = MonitorStatsCallback(rw)
        logs: dict[str, Any] = {"loss": 0.5}
        cb.on_log(args=None, state=None, control=None, logs=logs)
        assert "monitor/mean_score" in logs
        assert logs["loss"] == 0.5

    def test_does_not_overwrite_existing_keys(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw.fn(completions=["a"], prompts=["Hhack"])
        cb = MonitorStatsCallback(rw)
        logs = {"monitor/mean_score": 99.0, "loss": 0.1}
        cb.on_log(args=None, state=None, control=None, logs=logs)
        assert logs["monitor/mean_score"] == 99.0

    def test_no_logs_dict_is_safe(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        cb = MonitorStatsCallback(rw)
        # Should not raise when logs is None.
        cb.on_log(args=None, state=None, control=None, logs=None)

    def test_consume_clears_latest(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw.fn(completions=["a"], prompts=["Hhack"])
        cb = MonitorStatsCallback(rw)
        logs: dict[str, Any] = {}
        cb.on_log(args=None, state=None, control=None, logs=logs)
        assert logs  # first consume populates
        logs2: dict[str, Any] = {}
        cb.on_log(args=None, state=None, control=None, logs=logs2)
        # Second consume on the same step sees an emptied buffer.
        assert not logs2


class TestSmokeAcrossMultipleCalls:
    def test_history_accumulates_and_scores_vary(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=1.0)
        rw.fn(completions=["a", "b"], prompts=["Hhack", "Cclean"])
        rw.fn(completions=["c", "d"], prompts=["Cclean", "Cclean"])
        assert rw.stats.call_count == 2
        assert len(rw.stats.history) == 2
        # hack_fraction should be higher in the first call (one hacker).
        first = rw.stats.history[0]["monitor/hack_fraction"]
        second = rw.stats.history[1]["monitor/hack_fraction"]
        assert first >= second


def _assert_scores_finite(x: np.ndarray) -> None:
    assert np.isfinite(x).all()
