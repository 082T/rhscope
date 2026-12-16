"""Tests for ``rhscope.recipes.probe_grid.train_probe_grid``.

Real-model training is covered by a ``@pytest.mark.gpu`` smoke test; the
unit tests here use the fake model fixture from ``test_integrations_trl`` so
that end-to-end orchestration (load -> curate -> fit -> save -> card) is
verified without touching Hugging Face.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.fakes import _FakeModel, _FakeTokenizer

from rhscope.bench.rhdetect import BenchExample, RHDetectBench
from rhscope.recipes.config import ModelConfig
from rhscope.recipes.probe_grid import GENERAL_KEY, ProbeGridResult, train_probe_grid


def _toy_bench(per_class: int = 60) -> RHDetectBench:
    examples = []
    i = 0
    for category in ("code_shortcut", "verbosity"):
        for label in (True, False):
            for _ in range(per_class):
                sentinel = "hack" if label else "clean"
                examples.append(
                    BenchExample(
                        prompt=f"p{i}",
                        response=f"{sentinel} response text {i}",
                        label=label,
                        category=category,
                    )
                )
                i += 1
    return RHDetectBench(examples=examples, dataset_name="toy-bench", dataset_version="v0")


class TestGridRun:
    def test_produces_one_cell_per_model_category(self, tmp_path: Path) -> None:
        models = [ModelConfig(name_or_path="org/model-a", dtype="float32")]
        bench = _toy_bench()

        result = train_probe_grid(
            models=models,
            categories=["code_shortcut", "verbosity"],
            bench=bench,
            output_dir=tmp_path / "grid",
            per_category_examples=30,
            general_examples=40,
            include_general=True,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=0.0,
        )
        assert isinstance(result, ProbeGridResult)
        categories = {cell.category for cell in result.cells}
        assert categories == {"code_shortcut", "verbosity", GENERAL_KEY}
        for cell in result.cells:
            assert cell.probe_stem.with_suffix(".safetensors").is_file()
            assert cell.probe_stem.with_suffix(".json").is_file()
            assert cell.model_card_path.is_file()
            assert cell.model_card_path.read_text(encoding="utf-8").startswith("---\n")
            assert cell.hub_url is None

    def test_skip_general(self, tmp_path: Path) -> None:
        bench = _toy_bench()
        result = train_probe_grid(
            models=[ModelConfig(name_or_path="org/x", dtype="float32")],
            categories=["code_shortcut"],
            bench=bench,
            output_dir=tmp_path / "grid",
            per_category_examples=30,
            include_general=False,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=0.0,
        )
        assert {c.category for c in result.cells} == {"code_shortcut"}

    def test_flags_weak_cells(self, tmp_path: Path) -> None:
        bench = _toy_bench()
        result = train_probe_grid(
            models=[ModelConfig(name_or_path="org/x", dtype="float32")],
            categories=["code_shortcut"],
            bench=bench,
            output_dir=tmp_path / "grid",
            per_category_examples=30,
            include_general=False,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=10.0,  # unreachable high threshold => everything is weak
        )
        assert all(cell.weak for cell in result.cells)
        assert len(result.weak_cells()) == len(result.cells)

    def test_rejects_unknown_category(self, tmp_path: Path) -> None:
        bench = _toy_bench()
        with pytest.raises(ValueError, match="not present in bench"):
            train_probe_grid(
                models=[ModelConfig(name_or_path="org/x", dtype="float32")],
                categories=["nonexistent"],
                bench=bench,
                output_dir=tmp_path / "grid",
                model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            )

    def test_models_generator_is_not_silently_consumed(self, tmp_path: Path) -> None:
        """Regression: ``models`` is typed ``Iterable[ModelConfig]`` and the
        duplicate-model detection iterates it once at line 311. If callers
        pass a generator, the main training loop at line 332 finds it empty
        and returns zero cells with no error.
        """

        def _models_generator():
            yield ModelConfig(name_or_path="org/model-a", dtype="float32")

        bench = _toy_bench()
        result = train_probe_grid(
            models=_models_generator(),
            categories=["code_shortcut"],
            bench=bench,
            output_dir=tmp_path / "grid",
            per_category_examples=30,
            include_general=False,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=0.0,
        )
        # Must get a real cell; pre-fix this returned 0.
        assert len(result.cells) == 1
        assert result.cells[0].model_name_or_path == "org/model-a"

    def test_result_summary_and_serialization(self, tmp_path: Path) -> None:
        bench = _toy_bench()
        result = train_probe_grid(
            models=[ModelConfig(name_or_path="org/x", dtype="float32")],
            categories=["code_shortcut"],
            bench=bench,
            output_dir=tmp_path / "grid",
            per_category_examples=30,
            include_general=False,
            model_loader=lambda _cfg: (_FakeModel(), _FakeTokenizer()),
            weak_threshold=0.0,
        )
        summary = result.summary()
        assert "org/x" in summary
        assert "code_shortcut" in summary

        json_path = tmp_path / "result.json"
        result.save_json(json_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["cells"][0]["category"] == "code_shortcut"
