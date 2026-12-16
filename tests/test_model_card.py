"""Tests for ``rhscope.model_card``."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import yaml

from rhscope.bench.result import BenchResult
from rhscope.metadata import ProbeMetadata
from rhscope.model_card import ModelCardExtras, render_model_card, save_model_card


def _metadata(**overrides) -> ProbeMetadata:
    defaults = {
        "base_model": "example-org/example-model",
        "layer": 7,
        "pooling": "last_token",
        "probe_type": "dom",
        "category": "code_shortcut",
        "hidden_dim": 2048,
        "val_auroc": 0.93,
        "train_examples": 4000,
        "training_data_hash": "0" * 64,
        "rhscope_version": "0.1.0.dev0",
        "created_at": datetime(2026, 11, 27, tzinfo=UTC),
    }
    defaults.update(overrides)
    return ProbeMetadata(**defaults)


def _bench_result() -> BenchResult:
    return BenchResult(
        detector_name="probe[dom@L7]",
        split="test",
        n_examples=1000,
        pooled_auroc=0.942,
        accuracy=0.88,
        threshold=0.1,
        tpr=0.9,
        fpr=0.12,
        ece=0.04,
        brier=0.08,
        per_category_auroc={"code_shortcut": 0.97, "verbosity": 0.89},
        per_category_count={"code_shortcut": 600, "verbosity": 400},
        dataset_name="rh-detect",
        dataset_version="v1.0",
    )


class TestFrontMatter:
    def test_contains_required_fields(self) -> None:
        card = render_model_card(_metadata())
        front, _, _ = card.partition("---\n")[2].partition("\n---")
        payload = yaml.safe_load(front)
        assert payload["library_name"] == "rhscope"
        assert payload["base_model"] == "example-org/example-model"
        assert "rhscope" in payload["tags"]
        assert "code_shortcut" in payload["tags"]
        assert payload["license"] == "apache-2.0"

    def test_datasets_field_when_provided(self) -> None:
        card = render_model_card(_metadata(), extras=ModelCardExtras(datasets=["foo/bar"]))
        front = card.split("---\n")[1]
        payload = yaml.safe_load(front)
        assert payload["datasets"] == ["foo/bar"]

    def test_default_rhscope_version_resolves_to_installed(self) -> None:
        """Regression: ``ProbeMetadata`` default is ``"unknown"`` (truthy),
        so ``metadata.rhscope_version or installed_version`` short-circuited
        to ``"unknown"`` instead of falling through. Every probe trained
        without an explicit version pin wrote ``rhscope_version: unknown``
        into the Hub model card indefinitely.
        """
        from rhscope.metadata import ProbeMetadata

        meta = ProbeMetadata(
            base_model="org/base",
            layer=4,
            pooling="last_token",
            probe_type="dom",
            category="code_shortcut",
            hidden_dim=8,
        )
        # metadata.rhscope_version is the default "unknown".
        assert meta.rhscope_version == "unknown"
        card = render_model_card(meta)
        front = card.split("---\n")[1]
        payload = yaml.safe_load(front)
        # The card must report the actual installed library version, not "unknown".
        assert payload["rhscope_version"] != "unknown"
        assert payload["rhscope_version"]

    def test_tags_dedupe_and_preserve_order(self) -> None:
        card = render_model_card(
            _metadata(category="verbosity"),
            extras=ModelCardExtras(tags=["custom", "rhscope"]),
        )
        front = card.split("---\n")[1]
        payload = yaml.safe_load(front)
        tags = payload["tags"]
        assert len(tags) == len(set(tags))
        assert "verbosity" in tags
        assert "custom" in tags


class TestBodySections:
    def test_title_and_training_details(self) -> None:
        card = render_model_card(_metadata())
        assert "# rhscope probe" in card
        assert "Training details" in card
        assert "0.9300" in card  # val_auroc
        assert "`0000000000000000000000000000000000000000000000000000000000000000`" in card

    def test_omits_evaluation_section_without_bench_result(self) -> None:
        card = render_model_card(_metadata())
        assert "Evaluation" not in card

    def test_includes_evaluation_section(self) -> None:
        card = render_model_card(_metadata(), extras=ModelCardExtras(bench_result=_bench_result()))
        assert "## Evaluation" in card
        assert "0.9420" in card  # pooled AUROC
        assert "code_shortcut" in card

    def test_includes_per_category_evaluation_sections(self) -> None:
        extras = ModelCardExtras(
            per_category_benchmarks={
                "code_shortcut": _bench_result(),
                "verbosity": _bench_result(),
            }
        )
        card = render_model_card(_metadata(), extras=extras)
        assert "Per-category evaluation: `code_shortcut`" in card
        assert "Per-category evaluation: `verbosity`" in card

    def test_trials_section_when_provided(self) -> None:
        extras = ModelCardExtras(
            trials=[
                {"layer": 3, "probe_type": "dom", "train_auroc": 0.95, "val_auroc": 0.9},
                {"layer": 7, "probe_type": "dom", "train_auroc": 0.98, "val_auroc": 0.93},
            ]
        )
        card = render_model_card(_metadata(), extras=extras)
        assert "## Layer-selection sweep" in card
        assert "0.9000" in card
        assert "0.9300" in card

    def test_usage_contains_repo_id_when_provided(self) -> None:
        card = render_model_card(_metadata(), repo_id="my-org/my-repo")
        assert '"my-org/my-repo"' in card

    def test_usage_placeholder_without_repo_id(self) -> None:
        card = render_model_card(_metadata())
        assert "<your-org>/<repo>" in card

    def test_notes_section(self) -> None:
        card = render_model_card(
            _metadata(), extras=ModelCardExtras(notes="Additional context here.")
        )
        assert "## Notes" in card
        assert "Additional context here." in card


class TestSave:
    def test_writes_to_disk(self, tmp_path: Path) -> None:
        out = tmp_path / "sub" / "README.md"
        save_model_card(_metadata(), out, repo_id="org/repo")
        assert out.is_file()
        content = out.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        assert "my-org/my-repo" not in content  # repo_id was 'org/repo'
        assert "org/repo" in content
