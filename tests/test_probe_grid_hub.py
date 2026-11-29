"""Tests for the de-hardcoded hub_namespace surface on the probe grid."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.test_integrations_trl import _FakeModel, _FakeTokenizer

from rhscope.bench.rhdetect import BenchExample, RHDetectBench
from rhscope.recipes.config import ModelConfig
from rhscope.recipes.probe_grid import _default_repo_id, train_probe_grid


def _toy_bench() -> RHDetectBench:
    examples = []
    for i in range(30):
        label = i % 2 == 0
        examples.append(
            BenchExample(
                prompt=f"p{i}",
                response=("hack " * 3) if label else "clean",
                label=label,
                category="code_shortcut",
            )
        )
    return RHDetectBench(examples=examples)


class TestDefaultRepoId:
    def test_builds_from_namespace(self) -> None:
        assert _default_repo_id("Qwen/Qwen3-1.5B", "code_shortcut", "myorg") == (
            "myorg/Qwen--Qwen3-1.5B-code_shortcut"
        )

    def test_empty_namespace_raises(self) -> None:
        with pytest.raises(ValueError, match="hub_namespace"):
            _default_repo_id("Qwen/Qwen3-1.5B", "code_shortcut", "")


class TestTrainProbeGridHubGuards:
    def test_no_namespace_required_when_not_pushing(self, tmp_path: Path) -> None:
        """The grid trainer should NOT demand a hub_namespace when just saving locally."""
        result = train_probe_grid(
            models=[ModelConfig(name_or_path="org/x", dtype="float32")],
            categories=["code_shortcut"],
            bench=_toy_bench(),
            output_dir=tmp_path / "grid",
            per_category_examples=20,
            include_general=False,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=0.0,
            # push_to_hub=False, hub_namespace=None (defaults)
        )
        assert len(result.cells) == 1
        assert result.cells[0].hub_url is None

    def test_pushing_without_namespace_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="hub_namespace"):
            train_probe_grid(
                models=[ModelConfig(name_or_path="org/x", dtype="float32")],
                categories=["code_shortcut"],
                bench=_toy_bench(),
                output_dir=tmp_path / "grid",
                per_category_examples=20,
                include_general=False,
                model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
                weak_threshold=0.0,
                push_to_hub=True,
                hub_namespace=None,
            )

    def test_card_omits_repo_id_without_namespace(self, tmp_path: Path) -> None:
        """When no namespace is given and we're not pushing, the model card should
        render with the placeholder rather than an assumed 'rhscope/...' path."""
        result = train_probe_grid(
            models=[ModelConfig(name_or_path="org/x", dtype="float32")],
            categories=["code_shortcut"],
            bench=_toy_bench(),
            output_dir=tmp_path / "grid",
            per_category_examples=20,
            include_general=False,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=0.0,
        )
        card_text = result.cells[0].model_card_path.read_text(encoding="utf-8")
        assert "<your-org>/<repo>" in card_text
        assert "rhscope/" not in card_text or "github.com/rhscope/rhscope" in card_text
