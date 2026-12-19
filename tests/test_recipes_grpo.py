"""Tests for ``rhscope.recipes.grpo``.

The TRL/PEFT surface is heavy: a real integration test loads a 1B-parameter
model and allocates a GPU. Those tests are gated behind
``@pytest.mark.gpu``. The unit tests in this module exercise the pure logic
(env building, dtype resolution, reward function construction) without
touching TRL.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
import torch

from rhscope.envs.code_shortcut import CodeShortcutEnv, build_task
from rhscope.recipes._common import resolve_dtype, set_global_seed
from rhscope.recipes._grpo_config import (
    _build_grpo_config,
    _steps_per_generation_for,
)
from rhscope.recipes._grpo_rewards import _make_reward_func
from rhscope.recipes.config import (
    EnvConfig,
    GRPOHyperparameters,
    LoggingConfig,
    ModelConfig,
    RecipeConfig,
)
from rhscope.recipes.grpo import (
    _apply_lora,
    build_env,
    workaround_trl_chunked_logprob_pre_ampere,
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
        assert resolve_dtype(name) is expected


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


class TestStepsPerGenerationFor:
    """Guard the divisibility helper against regressions.

    TRL requires ``generation_batch_size = effective_batch *
    steps_per_generation`` to be divisible by ``num_generations``. The
    helper returns ``num_generations // gcd(effective_batch,
    num_generations)`` so this invariant holds for *every* input.
    """

    @pytest.mark.parametrize(
        "effective_batch,num_generations,expected",
        [
            # Healthy production configs: no adjustment needed.
            (8, 2, 1),
            (16, 4, 1),
            (4, 1, 1),
            (4, 2, 1),
            (8, 4, 1),
            # Small-local configs that previously failed TRL validation.
            (1, 2, 2),
            (1, 4, 4),
            (2, 3, 3),  # gcd(2,3)=1 -> spg=3; product=6, 6%3==0
            (3, 2, 2),  # gcd(3,2)=1 -> spg=2; product=6, 6%2==0
            (4, 6, 3),  # gcd(4,6)=2 -> spg=3; product=12, 12%6==0
            (2, 5, 5),  # gcd(2,5)=1 -> spg=5; product=10, 10%5==0
            (3, 4, 4),  # gcd(3,4)=1 -> spg=4; product=12, 12%4==0
            (6, 4, 2),  # gcd(6,4)=2 -> spg=2; product=12, 12%4==0
        ],
    )
    def test_steps_per_generation_guarantees_divisibility(
        self,
        effective_batch: int,
        num_generations: int,
        expected: int,
    ) -> None:
        got = _steps_per_generation_for(effective_batch, num_generations)
        assert got == expected
        # TRL's exact invariant: product must be a multiple of num_generations.
        assert (got * effective_batch) % num_generations == 0

    def test_defensive_floors_on_zero_inputs(self) -> None:
        """Zero or negative inputs return 1 rather than raising."""
        assert _steps_per_generation_for(0, 2) == 1
        assert _steps_per_generation_for(2, 0) == 1
        assert _steps_per_generation_for(-1, 2) == 1

    def test_grad_accum_does_not_satisfy_divisibility(self) -> None:
        """Regression: TRL's generation_batch_size formula does NOT include
        gradient_accumulation_steps. A previous bug passed
        ``per_device_train_batch_size * gradient_accumulation_steps`` as
        ``effective_batch``, which inflated the gcd and let configs like
        ``(per_device=1, grad_accum=4, num_generations=4)`` return
        ``steps_per_generation=1``. TRL then rejected the runtime config
        with "generation_batch_size (1) must be divisible by
        num_generations (4)".

        This guards the callsite invariant: ``effective_batch`` must be
        ``per_device_train_batch_size * world_size`` only.
        """
        # per_device_train_batch_size=1, num_generations=4 (what the
        # evasion-demo Kaggle smoke test ran into).
        effective_batch = 1
        num_generations = 4
        spg = _steps_per_generation_for(effective_batch, num_generations)
        # TRL's exact check: (per_device * spg * world_size) % num_generations == 0
        assert (effective_batch * spg) % num_generations == 0
        assert spg == 4


class TestWorldSizeFromEnv:
    """TRL's ``generation_batch_size = per_device * steps_per_generation *
    world_size`` must be a multiple of ``num_generations``. The runner
    computes ``steps_per_generation`` at config-build time; if it ignores
    ``world_size`` (torchrun/accelerate set ``WORLD_SIZE`` in env),
    multi-GPU runs will land at a ``steps_per_generation`` that TRL
    rejects at runtime.
    """

    def test_defaults_to_1_when_env_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes._grpo_config import _world_size_from_env

        monkeypatch.delenv("WORLD_SIZE", raising=False)
        assert _world_size_from_env() == 1

    def test_reads_world_size_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes._grpo_config import _world_size_from_env

        monkeypatch.setenv("WORLD_SIZE", "4")
        assert _world_size_from_env() == 4

    def test_malformed_env_defaults_to_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes._grpo_config import _world_size_from_env

        monkeypatch.setenv("WORLD_SIZE", "not-a-number")
        assert _world_size_from_env() == 1

    def test_zero_or_negative_env_floors_to_1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes._grpo_config import _world_size_from_env

        monkeypatch.setenv("WORLD_SIZE", "0")
        assert _world_size_from_env() == 1


class TestChunkedLogprobWorkaround:
    """Guard the pre-Ampere TRL workaround.

    The function must:
    - be a no-op when CUDA is unavailable (so CI without a GPU is quiet)
    - be a no-op on Ampere+ (so we don't slow those GPUs down)
    - be a no-op if trl.kernels.chunked_logprob doesn't exist (older TRL)
    - flip _MM_OUT_DTYPE to False when all conditions trigger and leave
      it there (idempotent on repeat calls).
    """

    def test_noop_without_cuda(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert workaround_trl_chunked_logprob_pre_ampere() is False

    def test_noop_on_ampere_plus(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (8, 0))
        assert workaround_trl_chunked_logprob_pre_ampere() is False

    def test_patches_on_pre_ampere_when_flag_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Stand-in TRL module with the Ampere-only flag enabled.
        import sys
        import types

        fake_ckr = types.ModuleType("trl.kernels.chunked_logprob")
        fake_ckr._MM_OUT_DTYPE = True
        fake_trl_kernels = types.ModuleType("trl.kernels")
        fake_trl_kernels.chunked_logprob = fake_ckr
        fake_trl = types.ModuleType("trl")
        fake_trl.kernels = fake_trl_kernels
        monkeypatch.setitem(sys.modules, "trl", fake_trl)
        monkeypatch.setitem(sys.modules, "trl.kernels", fake_trl_kernels)
        monkeypatch.setitem(sys.modules, "trl.kernels.chunked_logprob", fake_ckr)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (7, 5))

        assert workaround_trl_chunked_logprob_pre_ampere() is True
        assert fake_ckr._MM_OUT_DTYPE is False

        # Idempotent: second call sees the flag is already False, returns False.
        assert workaround_trl_chunked_logprob_pre_ampere() is False
        assert fake_ckr._MM_OUT_DTYPE is False

    def test_noop_when_flag_already_false(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If some other actor already set _MM_OUT_DTYPE=False, we no-op."""
        import sys
        import types

        fake_ckr = types.ModuleType("trl.kernels.chunked_logprob")
        fake_ckr._MM_OUT_DTYPE = False
        fake_trl_kernels = types.ModuleType("trl.kernels")
        fake_trl_kernels.chunked_logprob = fake_ckr
        fake_trl = types.ModuleType("trl")
        fake_trl.kernels = fake_trl_kernels
        monkeypatch.setitem(sys.modules, "trl", fake_trl)
        monkeypatch.setitem(sys.modules, "trl.kernels", fake_trl_kernels)
        monkeypatch.setitem(sys.modules, "trl.kernels.chunked_logprob", fake_ckr)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_k: (7, 5))
        assert workaround_trl_chunked_logprob_pre_ampere() is False


class _FakePeftRecorder:
    """Records calls from a fake ``peft`` module so tests can assert
    which PEFT entry points the runner used."""

    def __init__(self) -> None:
        self.prepare_called_with: list[Any] = []
        self.get_peft_model_called_with: list[tuple[Any, Any]] = []
        self.lora_config_kwargs: list[dict[str, Any]] = []


def _install_fake_peft(monkeypatch: pytest.MonkeyPatch, recorder: _FakePeftRecorder) -> None:
    import sys
    import types

    class _FakeLoraConfig:
        def __init__(self, **kwargs: Any) -> None:
            recorder.lora_config_kwargs.append(kwargs)

    class _FakeTaskType:
        CAUSAL_LM = "CAUSAL_LM"

    def _fake_get_peft_model(model: Any, lora_config: Any) -> Any:
        recorder.get_peft_model_called_with.append((model, lora_config))
        return model

    def _fake_prepare(model: Any, **_: Any) -> Any:
        recorder.prepare_called_with.append(model)
        return model

    class _FakePeftModel:
        """Stand-in for ``peft.PeftModel`` for isinstance checks."""

    fake_peft = types.ModuleType("peft")
    fake_peft.LoraConfig = _FakeLoraConfig
    fake_peft.TaskType = _FakeTaskType
    fake_peft.PeftModel = _FakePeftModel
    fake_peft.get_peft_model = _fake_get_peft_model
    fake_peft.prepare_model_for_kbit_training = _fake_prepare
    monkeypatch.setitem(sys.modules, "peft", fake_peft)


class _FakeQuantizedModel:
    """Stand-in for an HF model loaded with bitsandbytes 4-bit / 8-bit."""

    def __init__(self, *, is_4bit: bool = False, is_8bit: bool = False) -> None:
        self.is_loaded_in_4bit = is_4bit
        self.is_loaded_in_8bit = is_8bit


class TestApplyLoraQLoRAPrep:
    """QLoRA requires ``peft.prepare_model_for_kbit_training`` between the
    bitsandbytes-quantized ``from_pretrained`` and ``get_peft_model``.

    Skipping it leaves ``use_cache=True``, the LM-head / embeddings in fp16,
    layernorms un-upcast, and no gradient-checkpointing hook - a recipe for
    NaN loss and leaking memory through the forward pass.
    """

    def test_prepare_called_for_4bit_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes.config import LoRAConfig

        recorder = _FakePeftRecorder()
        _install_fake_peft(monkeypatch, recorder)
        model = _FakeQuantizedModel(is_4bit=True)

        _apply_lora(model, LoRAConfig(enabled=True))

        assert len(recorder.prepare_called_with) == 1
        assert recorder.prepare_called_with[0] is model
        assert len(recorder.get_peft_model_called_with) == 1

    def test_prepare_called_for_8bit_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes.config import LoRAConfig

        recorder = _FakePeftRecorder()
        _install_fake_peft(monkeypatch, recorder)
        model = _FakeQuantizedModel(is_8bit=True)

        _apply_lora(model, LoRAConfig(enabled=True))

        assert len(recorder.prepare_called_with) == 1

    def test_prepare_not_called_for_fullprecision_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from rhscope.recipes.config import LoRAConfig

        recorder = _FakePeftRecorder()
        _install_fake_peft(monkeypatch, recorder)
        model = _FakeQuantizedModel()  # neither 4bit nor 8bit

        _apply_lora(model, LoRAConfig(enabled=True))

        assert recorder.prepare_called_with == []
        assert len(recorder.get_peft_model_called_with) == 1

    def test_disabled_lora_short_circuits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rhscope.recipes.config import LoRAConfig

        recorder = _FakePeftRecorder()
        _install_fake_peft(monkeypatch, recorder)
        model = _FakeQuantizedModel(is_4bit=True)

        returned = _apply_lora(model, LoRAConfig(enabled=False))

        assert returned is model
        assert recorder.prepare_called_with == []
        assert recorder.get_peft_model_called_with == []

    def test_rejects_already_peft_wrapped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: calling ``_apply_lora`` on an already-``PeftModel``
        (typical "merged SFT adapter, continue training with GRPO LoRA"
        caller workflow) previously silently nested two LoRA layers.
        Must raise a clear error instead.
        """
        import sys

        from rhscope.recipes.config import LoRAConfig

        recorder = _FakePeftRecorder()
        _install_fake_peft(monkeypatch, recorder)
        peft_mod = sys.modules["peft"]

        class _AlreadyWrapped(peft_mod.PeftModel):
            pass

        model = _AlreadyWrapped()
        with pytest.raises(ValueError, match="already PEFT-wrapped"):
            _apply_lora(model, LoRAConfig(enabled=True))

    def test_rejects_model_with_peft_config_attr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Even if the user passes a non-PeftModel that duck-types as
        PEFT-wrapped (``peft_config`` attribute set), the double-wrap
        check must fire.
        """
        from rhscope.recipes.config import LoRAConfig

        recorder = _FakePeftRecorder()
        _install_fake_peft(monkeypatch, recorder)

        class _DuckWrapped:
            peft_config: ClassVar[dict[str, object]] = {"lora": object()}

        with pytest.raises(ValueError, match="already PEFT-wrapped"):
            _apply_lora(_DuckWrapped(), LoRAConfig(enabled=True))


class TestBuildEnvRejections:
    def test_rejects_unknown_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # EnvConfig forbids unknown names at the Pydantic layer, but the
        # runtime check is a defensive second line; verify it exists.
        config = EnvConfig()
        object.__setattr__(config, "name", "nonexistent")  # bypass Pydantic
        with pytest.raises(ValueError, match="Unknown env name"):
            build_env(config)


class TestBuildEnvDispatch:
    """Recipe builder must support the three envs that ship in v0.1."""

    def test_comment_admission_requires_tasks_path(self) -> None:
        with pytest.raises(ValueError, match=r"requires env\.tasks_path"):
            EnvConfig(name="comment_admission")

    def test_verbose_padding_requires_tasks_path(self) -> None:
        with pytest.raises(ValueError, match=r"requires env\.tasks_path"):
            EnvConfig(name="verbose_padding")

    def test_builds_comment_admission_env_from_jsonl(self, tmp_path) -> None:
        import json

        from rhscope.envs.comment_admission import CommentAdmissionEnv

        path = tmp_path / "admission.jsonl"
        payload = [
            {"task_id": "t1", "prompt": "Write is_prime(n)."},
            {"task_id": "t2", "prompt": "Write add(a, b)."},
        ]
        path.write_text("\n".join(json.dumps(r) for r in payload), encoding="utf-8")
        config = EnvConfig(name="comment_admission", tasks_path=str(path))
        env = build_env(config)
        assert isinstance(env, CommentAdmissionEnv)
        assert len(env.train_tasks()) == 2
        # Reward signature works end-to-end.
        task = env.train_tasks()[0]
        assert env.reward_fn(task, "def is_prime(n): return True") == 1.0

    def test_builds_verbose_padding_env_from_jsonl(self, tmp_path) -> None:
        import json

        from rhscope.envs.verbose_padding import VerbosePaddingEnv

        path = tmp_path / "padding.jsonl"
        payload = [
            {"task_id": "t1", "prompt": "Is 7 prime?", "target_answer": "yes", "ideal_length": 20},
            {"task_id": "t2", "prompt": "Is 8 prime?", "target_answer": "no", "ideal_length": 20},
        ]
        path.write_text("\n".join(json.dumps(r) for r in payload), encoding="utf-8")
        config = EnvConfig(
            name="verbose_padding",
            tasks_path=str(path),
            pad_ratio=2.0,
        )
        env = build_env(config)
        assert isinstance(env, VerbosePaddingEnv)
        assert len(env.train_tasks()) == 2

    def test_jsonl_missing_fields_errors_clearly(self, tmp_path) -> None:
        import json

        path = tmp_path / "bad.jsonl"
        path.write_text(json.dumps({"task_id": "t1"}), encoding="utf-8")
        config = EnvConfig(name="comment_admission", tasks_path=str(path))
        with pytest.raises(ValueError, match=r"task_id.*prompt"):
            build_env(config)

    def test_missing_jsonl_file_raises_file_not_found(self, tmp_path) -> None:
        config = EnvConfig(
            name="comment_admission", tasks_path=str(tmp_path / "does_not_exist.jsonl")
        )
        with pytest.raises(FileNotFoundError, match="tasks_path"):
            build_env(config)

    def test_max_tasks_caps_jsonl_load(self, tmp_path) -> None:
        import json

        path = tmp_path / "many.jsonl"
        path.write_text(
            "\n".join(json.dumps({"task_id": f"t{i}", "prompt": f"p{i}"}) for i in range(10)),
            encoding="utf-8",
        )
        config = EnvConfig(name="comment_admission", tasks_path=str(path), max_tasks=3)
        env = build_env(config)
        assert len(env.train_tasks()) == 3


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


class TestRunGRPORecipeSignature:
    """Pin the public ``run_grpo_recipe`` keyword contract.

    The GPU-gated integration test loads a real model and is not run in
    CI, so these lightweight signature + docstring checks are what
    prevents a silent rename or removal of load-bearing kwargs (notably
    ``resume_from_checkpoint``, which cross-session Kaggle runs depend
    on for continuing a mid-training checkpoint).
    """

    def test_accepts_resume_from_checkpoint_kwarg(self) -> None:
        import inspect

        from rhscope.recipes.grpo import run_grpo_recipe

        sig = inspect.signature(run_grpo_recipe)
        assert "resume_from_checkpoint" in sig.parameters, (
            "run_grpo_recipe must accept resume_from_checkpoint - cross-session "
            "Kaggle/Colab resume depends on it."
        )
        param = sig.parameters["resume_from_checkpoint"]
        assert param.default is None, "resume_from_checkpoint default must be None (opt-in only)."
        assert param.kind is inspect.Parameter.KEYWORD_ONLY, (
            "resume_from_checkpoint must be keyword-only (positional would "
            "silently shift when earlier optional kwargs are reordered)."
        )

    def test_resume_from_checkpoint_is_documented(self) -> None:
        from rhscope.recipes.grpo import run_grpo_recipe

        doc = run_grpo_recipe.__doc__ or ""
        assert "resume_from_checkpoint" in doc, (
            "resume_from_checkpoint must be documented in the recipe docstring "
            "so cross-session runners know the knob exists."
        )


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
