"""Monitor-section tests for ``rhscope.recipes.config``.

The main config schema is covered in ``test_recipes_config.py``; this file
covers the monitor section specifically.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rhscope.recipes import MonitorConfig, RecipeConfig


def _minimal(**monitor_overrides):
    return {
        "model": {"name_or_path": "foo/bar"},
        "monitor": monitor_overrides,
    }


class TestMonitorConfigDefaults:
    def test_disabled_by_default(self) -> None:
        cfg = RecipeConfig.model_validate({"model": {"name_or_path": "foo/bar"}})
        assert cfg.monitor.probe is None
        assert cfg.monitor.penalty_coef == 0.0
        assert cfg.monitor.strict_base_model is True


class TestMonitorConfigAcceptance:
    def test_probe_path_accepted(self) -> None:
        cfg = RecipeConfig.model_validate(_minimal(probe="./my_probe"))
        assert cfg.monitor.probe == "./my_probe"

    def test_hub_id_accepted(self) -> None:
        cfg = RecipeConfig.model_validate(_minimal(probe="rhscope/qwen3-1.5b-general"))
        assert cfg.monitor.probe == "rhscope/qwen3-1.5b-general"

    def test_penalty_coef_requires_non_negative(self) -> None:
        with pytest.raises(ValidationError):
            MonitorConfig(penalty_coef=-0.1)

    def test_batch_size_and_max_length_positive(self) -> None:
        with pytest.raises(ValidationError):
            MonitorConfig(batch_size=0)
        with pytest.raises(ValidationError):
            MonitorConfig(max_length=0)

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            MonitorConfig(unknown_field="oops")  # type: ignore[call-arg]

    def test_strict_toggle(self) -> None:
        cfg = MonitorConfig(strict_base_model=False)
        assert cfg.strict_base_model is False
