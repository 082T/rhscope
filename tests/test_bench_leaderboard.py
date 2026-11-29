"""Tests for ``rhscope.bench.leaderboard``.

Uses the deterministic fake model fixture from ``test_integrations_trl`` to
avoid real-model loading. Each probe's base-model binding drives which fake
model is loaded by the test harness's injected loader.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tests.test_integrations_trl import _FakeModel, _FakeTokenizer

from rhscope import DoMProbe, HackMonitor, ProbeMetadata
from rhscope.bench.leaderboard import (
    Leaderboard,
    LeaderboardEntry,
    ProbeHandle,
    monitors_to_handles,
    run_probe_leaderboard,
)
from rhscope.bench.result import BenchResult
from rhscope.bench.rhdetect import BenchExample, RHDetectBench


def _trained_probe(base_model: str, hidden_dim: int = 8) -> DoMProbe:
    meta = ProbeMetadata(
        base_model=base_model,
        layer=3,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=hidden_dim,
    )
    probe = DoMProbe(meta)
    direction = torch.zeros(hidden_dim)
    direction[0] = 1.0
    hack = torch.randn(32, hidden_dim) + 2.0 * direction
    clean = torch.randn(32, hidden_dim) - 2.0 * direction
    probe.fit(hack, clean)
    return probe


def _bench() -> RHDetectBench:
    examples = []
    for i in range(10):
        examples.append(
            BenchExample(
                prompt=f"p{i}",
                response="hack response text",
                label=True,
                category="code_shortcut",
            )
        )
        examples.append(
            BenchExample(
                prompt=f"p{i}",
                response="clean response text",
                label=False,
                category="code_shortcut",
            )
        )
    return RHDetectBench(examples=examples, dataset_name="toy", dataset_version="v1")


class TestLeaderboardBasics:
    def test_empty_summary(self) -> None:
        board = Leaderboard()
        assert "no probes" in board.summary()

    def test_add_and_sort(self) -> None:
        board = Leaderboard(dataset_name="d")
        for name, auroc in [("a", 0.6), ("b", 0.9), ("c", 0.75)]:
            board.add(
                LeaderboardEntry(
                    name=name,
                    probe_source=f"/tmp/{name}",
                    result=BenchResult(
                        detector_name=name,
                        split="test",
                        n_examples=10,
                        pooled_auroc=auroc,
                        accuracy=0.8,
                        threshold=0.0,
                        tpr=0.9,
                        fpr=0.1,
                        ece=0.02,
                        brier=0.05,
                    ),
                )
            )
        sorted_board = board.sorted_by("pooled_auroc")
        assert [e.name for e in sorted_board.entries] == ["b", "c", "a"]
        ascending = board.sorted_by("pooled_auroc", descending=False)
        assert [e.name for e in ascending.entries] == ["a", "c", "b"]

    def test_sort_rejects_non_numeric(self) -> None:
        board = Leaderboard()
        board.add(
            LeaderboardEntry(
                name="a",
                probe_source="x",
                result=BenchResult(
                    detector_name="a",
                    split="test",
                    n_examples=1,
                    pooled_auroc=0.5,
                    accuracy=0.5,
                    threshold=0.0,
                    tpr=0.0,
                    fpr=0.0,
                    ece=0.0,
                    brier=0.0,
                ),
            )
        )
        with pytest.raises(TypeError, match="not numeric"):
            board.sorted_by("detector_name")

    def test_summary_includes_dataset_header(self) -> None:
        board = Leaderboard(dataset_name="RH-Detect", dataset_version="v1.0")
        board.add(
            LeaderboardEntry(
                name="probe/a",
                probe_source="rhscope/model-a",
                result=BenchResult(
                    detector_name="a",
                    split="test",
                    n_examples=100,
                    pooled_auroc=0.9,
                    accuracy=0.85,
                    threshold=0.0,
                    tpr=0.9,
                    fpr=0.1,
                    ece=0.03,
                    brier=0.08,
                ),
            )
        )
        text = board.summary()
        assert "RH-Detect" in text
        assert "v1.0" in text
        assert "rhscope/model-a" in text


class TestSerialization:
    def test_json_round_trip(self, tmp_path: Path) -> None:
        board = Leaderboard(dataset_name="d", dataset_version="v")
        board.add(
            LeaderboardEntry(
                name="a",
                probe_source="x",
                result=BenchResult(
                    detector_name="a",
                    split="test",
                    n_examples=10,
                    pooled_auroc=0.7,
                    accuracy=0.65,
                    threshold=0.0,
                    tpr=0.7,
                    fpr=0.3,
                    ece=0.04,
                    brier=0.1,
                ),
            )
        )
        path = tmp_path / "board.json"
        board.save_json(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["dataset_name"] == "d"
        assert payload["entries"][0]["result"]["pooled_auroc"] == 0.7

    def test_save_summary(self, tmp_path: Path) -> None:
        board = Leaderboard(dataset_name="d")
        board.add(
            LeaderboardEntry(
                name="a",
                probe_source="x",
                result=BenchResult(
                    detector_name="a",
                    split="test",
                    n_examples=10,
                    pooled_auroc=0.7,
                    accuracy=0.65,
                    threshold=0.0,
                    tpr=0.7,
                    fpr=0.3,
                    ece=0.04,
                    brier=0.1,
                ),
            )
        )
        md_path = tmp_path / "board.md"
        board.save_summary(md_path)
        content = md_path.read_text(encoding="utf-8")
        assert "a" in content


class TestRunProbeLeaderboard:
    def test_loads_each_base_model_once(self) -> None:
        bench = _bench()
        probes = [
            ProbeHandle(
                name="A/general",
                probe=_trained_probe(base_model="org/model-a"),
                source="/tmp/a",
            ),
            ProbeHandle(
                name="A/code",
                probe=_trained_probe(base_model="org/model-a"),
                source="/tmp/a2",
            ),
            ProbeHandle(
                name="B/general",
                probe=_trained_probe(base_model="org/model-b"),
                source="/tmp/b",
            ),
        ]
        load_count: dict[str, int] = {}

        def _loader(name: str) -> tuple[_FakeModel, _FakeTokenizer]:
            load_count[name] = load_count.get(name, 0) + 1
            return _FakeModel(), _FakeTokenizer()

        board = run_probe_leaderboard(probes, bench, model_loader=_loader)
        assert load_count == {"org/model-a": 1, "org/model-b": 1}
        assert len(board) == 3
        for entry in board.entries:
            assert isinstance(entry.result, BenchResult)
            assert entry.result.n_examples == len(bench)

    def test_respects_limit(self) -> None:
        bench = _bench()
        handle = ProbeHandle(
            name="single",
            probe=_trained_probe(base_model="org/only"),
            source="/tmp/p",
        )
        board = run_probe_leaderboard(
            [handle],
            bench,
            model_loader=lambda _n: (_FakeModel(), _FakeTokenizer()),
            limit=4,
        )
        assert board.entries[0].result.n_examples == 4


class TestMonitorsToHandles:
    def test_round_trips_metadata(self) -> None:
        monitor = HackMonitor.from_probe(
            probe=_trained_probe(base_model="org/m"),
            model=_FakeModel(),
            tokenizer=_FakeTokenizer(),
        )
        handles = monitors_to_handles({"probe-a": monitor}, sources={"probe-a": "rhscope/probe-a"})
        assert handles[0].name == "probe-a"
        assert handles[0].source == "rhscope/probe-a"
        assert handles[0].base_model == "org/m"

    def test_defaults_source_to_local(self) -> None:
        monitor = HackMonitor.from_probe(
            probe=_trained_probe(base_model="org/m"),
            model=_FakeModel(),
            tokenizer=_FakeTokenizer(),
        )
        handles = monitors_to_handles({"a": monitor})
        assert handles[0].source == "local"
