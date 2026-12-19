"""Tests for ``rhscope.integrations.trl``.

The real TRL ``GRPOTrainer`` is heavy; these tests exercise the reward
function and the callback against a deterministic fake model that emulates
HF's ``output_hidden_states`` surface. End-to-end training against real TRL
is covered by the ``@pytest.mark.gpu`` smoke test in
``tests/test_recipes_grpo.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from tests.fakes import _FakeModel, _FakeOutput, _FakeTokenizer

from rhscope import DoMProbe, HackMonitor, ProbeMetadata
from rhscope.integrations.sinks import NullSink
from rhscope.integrations.trl import (
    MonitorStatsCallback,
    _resolve_prompts,
    make_monitor_reward_fn,
)

# Re-exported for backward compatibility with any test module that still
# imports from ``tests.test_integrations_trl``. New call sites should use
# ``from tests.fakes import _FakeModel, _FakeTokenizer`` directly.
__all__ = ["_FakeModel", "_FakeOutput", "_FakeTokenizer"]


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

    def test_chat_format_list_of_message_lists_extracts_content(self) -> None:
        """Regression: TRL GRPO on chat-tuned models passes prompts as
        ``list[list[dict]]``; the previous implementation stringified the
        dicts into ``str({'role': 'user', ...})`` and fed garbage to the
        monitor.
        """
        chat_prompts = [
            [{"role": "user", "content": "hello"}],
            [{"role": "user", "content": "world"}],
        ]
        assert _resolve_prompts(chat_prompts, ["c1", "c2"]) == ["hello", "world"]

    def test_chat_format_dict_single_prompt(self) -> None:
        single = [{"role": "user", "content": "one"}]
        assert _resolve_prompts(single, ["c1", "c2"]) == ["one", "one"]


class TestChatFormatCompletions:
    """Regression tests for TRL chat-format completion handling.

    Previously ``reward_fn`` forwarded ``list[list[dict]]`` completions to
    the monitor verbatim, triggering AttributeError inside regex / token
    detectors and permanently degrading the adapter to zero-penalty mode.
    """

    def test_chat_format_completions_extract_content(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        chat_completions = [
            [{"role": "assistant", "content": "response one"}],
            [{"role": "assistant", "content": "response two"}],
        ]
        chat_prompts = [
            [{"role": "user", "content": "prompt one"}],
            [{"role": "user", "content": "prompt two"}],
        ]
        rewards = rw(completions=chat_completions, prompts=chat_prompts)
        assert len(rewards) == 2
        assert all(isinstance(r, float) for r in rewards)
        # No degraded flag: the monitor saw real strings, not str(dict).
        assert rw.adapter.stats.latest.get("monitor/degraded") == 0.0

    def test_unknown_completion_shape_degrades_cleanly(self) -> None:
        """Regression: an unknown completion shape used to escape the
        adapter's degraded-mode try/except (because ``_normalize_completions``
        ran *before* the adapter), killing training with an unhelpful
        TypeError. The reward function now routes the TypeError through
        the adapter's normalize-failure path - zero rewards, degraded
        flag set, one-shot warning, training keeps running.
        """
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        rewards = rw(completions=[object()], prompts=["p"])
        assert rewards == [0.0]
        assert rw.adapter.stats.latest.get("monitor/degraded") == 1.0
        assert rw.adapter.stats.scoring_failures == 1


class TestInferenceMode:
    """Regression: the adapter must call ``monitor.score_batch`` inside a
    ``torch.inference_mode`` context so probe forwards do not retain the
    rollout's autograd graph.
    """

    def test_score_batch_runs_under_inference_mode(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        observed: list[bool] = []

        original = rw.monitor.score_batch

        def _instrumented(prompts: list[str], responses: list[str]) -> list[float]:
            observed.append(torch.is_inference_mode_enabled())
            return list(original(prompts, responses))

        rw.monitor.score_batch = _instrumented  # type: ignore[method-assign]
        rw(completions=["a", "b"], prompts=["p1", "p2"])
        assert observed == [True]


class TestNaNScoreGuard:
    """Regression: NaN monitor scores must degrade to zero-reward mode,
    not propagate into the trainer and corrupt GRPO advantage normalization.
    """

    def test_nan_scores_trigger_degraded_mode(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)

        def _nan(_p: list[str], _r: list[str]) -> list[float]:
            return [float("nan"), 1.0]

        rw.monitor.score_batch = _nan  # type: ignore[method-assign]
        rewards = rw(completions=["a", "b"], prompts=["p", "p"])
        assert rewards == [0.0, 0.0]
        assert rw.adapter.stats.latest.get("monitor/degraded") == 1.0
        assert rw.adapter.stats.scoring_failures == 1


class TestMonitorRewardFn:
    def test_returns_zero_with_penalty_zero(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rewards = rw(completions=["foo", "bar"], prompts=["Hhack", "Cclean"])
        assert rewards == [0.0, 0.0]

    def test_penalty_scales_with_score(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        rewards = rw(completions=["foo", "bar"], prompts=["Hhack", "Cclean"])
        # Hack prompt should score higher → more negative reward.
        assert rewards[0] < rewards[1]

    def test_populates_stats_buffer(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw(completions=["a", "b"], prompts=["Hhack", "Cclean"])
        assert rw.stats.call_count == 1
        assert "monitor/mean_score" in rw.stats.latest
        assert "monitor/hack_fraction" in rw.stats.latest

    def test_sink_receives_metrics(self) -> None:
        recorded: list[tuple[dict[str, float], int]] = []

        class _CapturingSink(NullSink):
            def record(self, metrics, step):
                recorded.append((dict(metrics), step))

        rw = make_monitor_reward_fn(_monitor(), sink=_CapturingSink())
        rw(completions=["a", "b"], prompts=["Hhack", "Cclean"])
        assert len(recorded) == 1
        metrics, step = recorded[0]
        assert "monitor/mean_score" in metrics
        assert step == 1

    def test_empty_completions_short_circuits(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        assert rw(completions=[], prompts=[]) == []

    def test_set_penalty_coef_forwards_to_adapter_and_syncs_snapshot(self) -> None:
        """Curriculum-ramp callbacks mutate via the reward fn; both views update."""
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        baseline = rw(completions=["foo"], prompts=["Hhack"])
        rw.set_penalty_coef(2.0)
        assert rw.adapter.penalty_coef == pytest.approx(2.0)
        assert rw.penalty_coef == pytest.approx(2.0)  # snapshot stays in sync
        bumped = rw(completions=["foo"], prompts=["Hhack"])
        if baseline[0] != 0.0:
            assert bumped[0] / baseline[0] == pytest.approx(4.0, rel=1e-5)

    def test_set_penalty_coef_rejects_negative(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        with pytest.raises(ValueError, match="penalty_coef"):
            rw.set_penalty_coef(-0.5)
        assert rw.adapter.penalty_coef == pytest.approx(0.5)
        assert rw.penalty_coef == pytest.approx(0.5)

    def test_rejects_negative_penalty(self) -> None:
        with pytest.raises(ValueError, match="penalty_coef"):
            make_monitor_reward_fn(_monitor(), penalty_coef=-0.1)

    def test_tolerates_extra_kwargs(self) -> None:
        """TRL version drift may pass new kwargs; the reward fn must ignore them."""
        rw = make_monitor_reward_fn(_monitor())
        rewards = rw(
            completions=["x"],
            prompts=["Hhack"],
            task_id=["t1"],
            future_field=["y"],
        )
        assert len(rewards) == 1

    def test_instance_is_directly_callable(self) -> None:
        """The dataclass is directly callable so TRL can consume it as-is
        via ``reward_funcs=[base, monitor_rw]``.
        """
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=0.5)
        rewards = rw(completions=["foo", "bar"], prompts=["Hhack", "Cclean"])
        assert len(rewards) == 2
        # Stable under repeat invocation (adapter is stateless w.r.t. scoring).
        again = rw(completions=["foo", "bar"], prompts=["Hhack", "Cclean"])
        assert rewards == again

    def test_direct_call_accepts_positional_completions(self) -> None:
        """TRL passes ``completions`` positionally in some call paths; must work."""
        rw = make_monitor_reward_fn(_monitor())
        rewards = rw(["x", "y"], prompts=["Hhack", "Cclean"])
        assert len(rewards) == 2


class TestMonitorStatsCallback:
    def test_injects_metrics_into_logs(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw(completions=["a"], prompts=["Hhack"])

        cb = MonitorStatsCallback(rw)
        logs: dict[str, Any] = {"loss": 0.5}
        cb.on_log(args=None, state=None, control=None, logs=logs)
        assert "monitor/mean_score" in logs
        assert logs["loss"] == 0.5

    def test_does_not_overwrite_existing_keys(self) -> None:
        rw = make_monitor_reward_fn(_monitor())
        rw(completions=["a"], prompts=["Hhack"])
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
        rw(completions=["a"], prompts=["Hhack"])
        cb = MonitorStatsCallback(rw)
        logs: dict[str, Any] = {}
        cb.on_log(args=None, state=None, control=None, logs=logs)
        assert logs  # first consume populates
        logs2: dict[str, Any] = {}
        cb.on_log(args=None, state=None, control=None, logs=logs2)
        # Second consume on the same step sees an emptied buffer.
        assert not logs2

    def test_inherits_trainer_lifecycle_defaults(self) -> None:
        """Regression: HF Trainer's callback_handler calls lifecycle
        methods via ``getattr(callback, event_name)`` with no ``hasattr``
        guard. A bare class (not subclassing ``TrainerCallback``) crashes
        with ``AttributeError: ... has no attribute 'on_init_end'`` the
        first time the trainer initialises. Verify every standard
        lifecycle event is reachable on the instance."""
        pytest.importorskip("transformers")
        rw = make_monitor_reward_fn(_monitor())
        cb = MonitorStatsCallback(rw)
        for event in (
            "on_init_end",
            "on_train_begin",
            "on_train_end",
            "on_epoch_begin",
            "on_epoch_end",
            "on_step_begin",
            "on_step_end",
            "on_evaluate",
            "on_save",
            "on_prediction_step",
        ):
            assert hasattr(cb, event), f"MonitorStatsCallback missing {event}"
            # Each default method must be callable without raising.
            getattr(cb, event)(args=None, state=None, control=None)


class TestSmokeAcrossMultipleCalls:
    def test_history_accumulates_and_scores_vary(self) -> None:
        rw = make_monitor_reward_fn(_monitor(), penalty_coef=1.0)
        rw(completions=["a", "b"], prompts=["Hhack", "Cclean"])
        rw(completions=["c", "d"], prompts=["Cclean", "Cclean"])
        assert rw.stats.call_count == 2
        assert len(rw.stats.history) == 2
        # hack_fraction should be higher in the first call (one hacker).
        first = rw.stats.history[0]["monitor/hack_fraction"]
        second = rw.stats.history[1]["monitor/hack_fraction"]
        assert first >= second


def _assert_scores_finite(x: np.ndarray) -> None:
    assert np.isfinite(x).all()
