"""Tests for ``rhscope.recipes.config``.

These are strict-schema validation tests. They do not touch TRL, PEFT,
transformers, or any dataset; the runner that consumes these configs is
tested separately with a mocked TRL.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rhscope.recipes import (
    GRPOHyperparameters,
    LoggingConfig,
    LoRAConfig,
    ModelConfig,
    MonitorConfig,
    RecipeConfig,
    load_recipe,
)


def _minimal_payload(**overrides) -> dict:
    """A payload that will pass validation."""
    base = {"model": {"name_or_path": "some-org/some-model"}}
    base.update(overrides)
    return base


class TestModelConfig:
    def test_minimal(self) -> None:
        m = ModelConfig(name_or_path="foo/bar")
        assert m.name_or_path == "foo/bar"
        assert m.dtype == "bfloat16"
        assert m.trust_remote_code is False
        assert m.revision is None

    def test_rejects_empty_name(self) -> None:
        with pytest.raises(ValidationError):
            ModelConfig(name_or_path="")

    def test_rejects_unknown_dtype(self) -> None:
        with pytest.raises(ValidationError):
            ModelConfig(name_or_path="foo", dtype="float128")  # type: ignore[arg-type]

    def test_load_in_4bit_defaults_off(self) -> None:
        m = ModelConfig(name_or_path="foo/bar")
        assert m.load_in_4bit is False
        assert m.load_in_8bit is False

    def test_load_in_4bit_accepts_true(self) -> None:
        m = ModelConfig(name_or_path="foo/bar", load_in_4bit=True)
        assert m.load_in_4bit is True
        assert m.load_in_8bit is False

    def test_load_in_8bit_accepts_true(self) -> None:
        m = ModelConfig(name_or_path="foo/bar", load_in_8bit=True)
        assert m.load_in_4bit is False
        assert m.load_in_8bit is True

    def test_rejects_both_quantization_flags(self) -> None:
        with pytest.raises(ValidationError, match="mutually exclusive"):
            ModelConfig(name_or_path="foo/bar", load_in_4bit=True, load_in_8bit=True)


class TestLoRAConfig:
    def test_default_target_modules(self) -> None:
        assert LoRAConfig().target_modules == "all-linear"

    def test_explicit_list(self) -> None:
        cfg = LoRAConfig(target_modules=["q_proj", "v_proj"])
        assert cfg.target_modules == ["q_proj", "v_proj"]

    def test_rejects_empty_list(self) -> None:
        with pytest.raises(ValidationError):
            LoRAConfig(target_modules=[])

    def test_rejects_non_string_entries(self) -> None:
        with pytest.raises(ValidationError):
            LoRAConfig(target_modules=["q_proj", ""])

    def test_rejects_bad_dropout(self) -> None:
        with pytest.raises(ValidationError):
            LoRAConfig(dropout=1.0)


class TestGRPOHyperparameters:
    def test_defaults(self) -> None:
        g = GRPOHyperparameters()
        assert g.num_generations >= 2
        assert g.max_steps >= 1

    def test_rejects_num_generations_too_small(self) -> None:
        with pytest.raises(ValidationError):
            GRPOHyperparameters(num_generations=1)

    def test_rejects_nonpositive_learning_rate(self) -> None:
        with pytest.raises(ValidationError):
            GRPOHyperparameters(learning_rate=0.0)


class TestMonitorConfig:
    def test_default_disables_monitor(self) -> None:
        assert MonitorConfig().probe is None

    def test_rejects_negative_penalty(self) -> None:
        with pytest.raises(ValidationError):
            MonitorConfig(penalty_coef=-0.1)


class TestLoggingConfig:
    def test_defaults(self) -> None:
        cfg = LoggingConfig()
        assert cfg.report_to == "tensorboard"
        assert cfg.save_steps >= 1

    def test_rejects_unknown_backend(self) -> None:
        with pytest.raises(ValidationError):
            LoggingConfig(report_to="prometheus")  # type: ignore[arg-type]


class TestRecipeConfig:
    def test_requires_model(self) -> None:
        with pytest.raises(ValidationError):
            RecipeConfig()  # type: ignore[call-arg]

    def test_default_sections(self) -> None:
        cfg = RecipeConfig(model=ModelConfig(name_or_path="foo/bar"))
        assert cfg.env.name == "code_shortcut"
        assert cfg.lora.enabled is True
        assert cfg.monitor.probe is None

    def test_extra_fields_forbidden_at_every_level(self) -> None:
        with pytest.raises(ValidationError):
            RecipeConfig.model_validate(
                {"model": {"name_or_path": "foo/bar"}, "unknown_section": {}}
            )

    def test_rejects_bf16_with_load_in_4bit(self) -> None:
        """Regression: mixed-precision autocast (``bf16=True``) on a model
        that was loaded with bitsandbytes 4-bit quantization would try to
        ``.to(bf16)`` the already-quantized weights and either crash or
        silently mismatch the autocast dtype against ``bnb_4bit_compute_dtype``.
        bitsandbytes already sets activation dtype via ``bnb_4bit_compute_dtype``;
        the training-side autocast knob must be left off.
        """
        with pytest.raises(ValidationError, match="load_in_4bit"):
            RecipeConfig.model_validate(
                {
                    "model": {"name_or_path": "foo/bar", "load_in_4bit": True},
                    "grpo": {"bf16": True},
                }
            )

    def test_rejects_fp16_with_load_in_8bit(self) -> None:
        with pytest.raises(ValidationError, match="load_in_8bit"):
            RecipeConfig.model_validate(
                {
                    "model": {"name_or_path": "foo/bar", "load_in_8bit": True},
                    "grpo": {"fp16": True},
                }
            )

    def test_accepts_bf16_without_quantization(self) -> None:
        """Baseline: bf16=True is fine for an un-quantized model."""
        cfg = RecipeConfig.model_validate(
            {
                "model": {"name_or_path": "foo/bar"},
                "grpo": {"bf16": True},
            }
        )
        assert cfg.grpo.bf16 is True
        assert cfg.model.load_in_4bit is False


class TestLoadRecipe:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_recipe(tmp_path / "nope.yaml")

    def test_round_trip_minimal(self, tmp_path: Path) -> None:
        path = tmp_path / "r.yaml"
        payload = _minimal_payload()
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        cfg = load_recipe(path)
        assert cfg.model.name_or_path == "some-org/some-model"

    def test_rejects_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_recipe(path)

    def test_rejects_non_mapping(self, tmp_path: Path) -> None:
        path = tmp_path / "list.yaml"
        path.write_text("- 1\n- 2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mapping"):
            load_recipe(path)

    def test_rejects_malformed_yaml(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("{this is: not :: valid", encoding="utf-8")
        with pytest.raises(ValueError, match="invalid YAML"):
            load_recipe(path)

    def test_default_yaml_is_valid(self) -> None:
        """The committed default recipe must parse and validate."""
        root = Path(__file__).resolve().parent.parent
        default = root / "recipes" / "grpo_default.yaml"
        assert default.is_file(), f"Missing default recipe at {default}"
        cfg = load_recipe(default)
        assert cfg.model.name_or_path  # non-empty by construction
        assert cfg.env.name == "code_shortcut"
