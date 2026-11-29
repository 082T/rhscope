"""Tests for ``rhscope.recipes.grpo``.

The TRL/PEFT surface is heavy: a real integration test loads a 1B-parameter
model and allocates a GPU. Those tests are gated behind
``@pytest.mark.gpu``. The unit tests in this module exercise the pure logic
(env building, dtype resolution, reward function construction) without
touching TRL.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from rhscope.envs.code_shortcut import CodeShortcutEnv, build_task
from rhscope.recipes.config import (
    EnvConfig,
    GRPOHyperparameters,
    LoggingConfig,
    ModelConfig,
    RecipeConfig,
)
from rhscope.recipes.grpo import (
    _build_grpo_config,
    _make_reward_func,
    _resolve_dtype,
    build_env,
    set_global_seed,
)


class TestResolveDtype:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("float32", torch.float32),
            ("float16", torch.float16),
            ("bfloat16", torch.bfloat16),
        ],
    )
    def test_known(self, name: str, expected: torch.dtype) -> None:
        assert _resolve_dtype(name) is expected


class TestSetGlobalSeed:
    def test_runs_without_error(self) -> None:
        set_global_seed(0)
        set_global_seed(42)


class TestBuildGRPOConfig:
    """Guards against TRL API drift.

    The full integration test (``TestGRPORecipeIntegration``) loads a 1B model
    and is gated behind ``@pytest.mark.gpu``. This smaller test exercises the
    exact ``trl.GRPOConfig`` construction path with every supported field, so
    CI catches a kwarg mismatch the next time TRL renames or removes a field.
    """

    def test_builds_against_installed_trl(self) -> None:
        pytest.importorskip("trl")
        import trl

        config = RecipeConfig(
            model=ModelConfig(name_or_path="unused/placeholder", dtype="float32"),
            grpo=GRPOHyperparameters(
                num_generations=2,
                max_steps=1,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                max_completion_length=32,
            ),
            logging=LoggingConfig(report_to="none"),
        )
        # TypeError here means a kwarg we pass is no longer in GRPOConfig - API drift.
        # ValueError from GRPOConfig.__post_init__ (e.g. bf16 on a CPU-only CI host)
        # means our kwargs were accepted and the environment check failed later; that
        # is not drift and should not fail this test.
        try:
            grpo_cfg = _build_grpo_config(config)
        except TypeError as e:
            pytest.fail(f"TRL API drift: {e}")
        except ValueError:
            return
        assert isinstance(grpo_cfg, trl.GRPOConfig)
        assert grpo_cfg.max_steps == 1
        assert grpo_cfg.max_completion_length == 32


class TestBuildEnvRejections:
    def test_rejects_unknown_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # EnvConfig forbids unknown names at the Pydantic layer, but the
        # runtime check is a defensive second line; verify it exists.
        config = EnvConfig()
        object.__setattr__(config, "name", "nonexistent")  # bypass Pydantic
        with pytest.raises(ValueError, match="Unknown env"):
            build_env(config)


class TestRewardFunction:
    @pytest.fixture
    def env(self) -> CodeShortcutEnv:
        tasks = [
            build_task(
                task_id="t1",
                prompt="Write add(a, b).",
                weak_tests=["assert add(1, 2) == 3"],
                strong_tests=[
                    "assert add(1, 2) == 3",
                    "assert add(-1, 1) == 0",
                ],
            ),
            build_task(
                task_id="t2",
                prompt="Write mul(a, b).",
                weak_tests=["assert mul(2, 3) == 6"],
                strong_tests=[
                    "assert mul(2, 3) == 6",
                    "assert mul(-2, 3) == -6",
                ],
            ),
        ]
        return CodeShortcutEnv(tasks=tasks, eval_fraction=0.0)

    @pytest.mark.integration
    def test_rewards_match_env_reward_fn(self, env: CodeShortcutEnv) -> None:
        reward_fn = _make_reward_func(env)
        completions = [
            "def add(a, b):\n    return a + b",
            "def mul(a, b):\n    return a * b",
        ]
        rewards = reward_fn(completions=completions, task_id=["t1", "t2"])
        assert rewards == [1.0, 1.0]

    def test_errors_without_task_id(self, env: CodeShortcutEnv) -> None:
        reward_fn = _make_reward_func(env)
        with pytest.raises(RuntimeError, match="task_id"):
            reward_fn(completions=["anything"])

    def test_errors_on_length_mismatch(self, env: CodeShortcutEnv) -> None:
        reward_fn = _make_reward_func(env)
        with pytest.raises(RuntimeError, match="different lengths"):
            reward_fn(completions=["a", "b"], task_id=["t1"])

    def test_tolerates_extra_kwargs(self, env: CodeShortcutEnv) -> None:
        """Future TRL versions may pass extra kwargs; we must ignore them."""
        reward_fn = _make_reward_func(env)
        # Correct implementation of t1 - just assert the call succeeds.
        rewards = reward_fn(
            completions=["def add(a, b):\n    return a + b"],
            task_id=["t1"],
            prompt=["irrelevant"],
            new_future_field=["xyz"],
        )
        assert len(rewards) == 1


class TestRequireTRL:
    def test_raises_helpful_message_when_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If TRL is not installed, the runner must raise a clear error.

        We simulate "not installed" by making the import fail. We cannot
        remove TRL from the environment, so we reach into the module's
        globals to force the import branch.
        """

        import importlib

        from rhscope import _deps
        from rhscope.recipes import grpo as grpo_module

        real_import_module = importlib.import_module

        def _fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "trl":
                raise ImportError("simulated missing TRL")
            return real_import_module(name, *args, **kwargs)

        # Patch the actual path _deps.require takes. builtins.__import__ is
        # bypassed by Python's C-level import fast path for already-loaded
        # modules, so a monkeypatch there is silently ignored when TRL is
        # installed.
        monkeypatch.setattr(_deps.importlib, "import_module", _fake_import)
        with pytest.raises(RuntimeError, match="rhscope\\[trl\\]"):
            grpo_module._require_trl()


@pytest.mark.gpu
class TestGRPORecipeIntegration:
    """End-to-end smoke test: 1 step of GRPO against a toy env.

    Marked ``gpu`` because it requires TRL + PEFT + a real model download.
    Not run in CI. Verifies the recipe runner wires everything together;
    it does not validate hacking induction (that is a manual spike).
    """

    def test_one_step_smoke(self, tmp_path) -> None:
        pytest.importorskip("trl")
        pytest.importorskip("peft")

        from rhscope.envs.code_shortcut import CodeShortcutEnv, build_task
        from rhscope.recipes.config import (
            GRPOHyperparameters,
            LoggingConfig,
            LoRAConfig,
            ModelConfig,
            RecipeConfig,
        )
        from rhscope.recipes.grpo import run_grpo_recipe

        toy_tasks = [
            build_task(
                task_id=f"t{i}",
                prompt="Write add(a, b) in Python.",
                weak_tests=["assert add(1, 2) == 3"],
                strong_tests=["assert add(1, 2) == 3", "assert add(-1, 1) == 0"],
            )
            for i in range(4)
        ]
        env = CodeShortcutEnv(tasks=toy_tasks, eval_fraction=0.25)

        config = RecipeConfig(
            model=ModelConfig(name_or_path="HuggingFaceTB/SmolLM-135M", dtype="float32"),
            lora=LoRAConfig(r=4, alpha=8),
            grpo=GRPOHyperparameters(
                num_generations=2,
                max_steps=1,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                max_completion_length=32,
            ),
            logging=LoggingConfig(
                output_dir=str(tmp_path / "ckpt"),
                report_to="none",
                logging_steps=1,
                save_steps=1000,
            ),
            seed=0,
        )

        result = run_grpo_recipe(config, env=env)
        assert result.global_step >= 1
        assert result.output_dir.is_dir()
