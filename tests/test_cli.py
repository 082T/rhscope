"""CLI smoke tests.

Deep behavior is tested in the modules each subcommand delegates to; this file
exercises argument parsing, help, and dispatch errors that are easy to regress
when flags change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rhscope import __version__
from rhscope.cli import _apply_overrides, _parse_layers, main


class TestParseLayers:
    def test_auto(self) -> None:
        assert _parse_layers("auto") == "auto"

    def test_single(self) -> None:
        assert _parse_layers("5") == [5]

    def test_multiple(self) -> None:
        assert _parse_layers("1, 2, 3") == [1, 2, 3]

    def test_rejects_garbage(self) -> None:
        with pytest.raises(ValueError, match="Could not parse"):
            _parse_layers("one,two")


class TestTopLevel:
    def test_help_exits_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main([]) == 0
        assert "rhscope" in capsys.readouterr().out

    def test_version_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["--version"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert __version__ in out

    def test_help_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        assert "rhscope" in capsys.readouterr().out


class TestEvalCommand:
    def test_eval_requires_probe_or_baseline(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        bench = tmp_path / "b.jsonl"
        bench.write_text("", encoding="utf-8")
        assert main(["eval", "--bench", str(bench)]) == 2
        assert "exactly one" in capsys.readouterr().err

    def test_eval_requires_bench(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["eval", "--baseline", "random"]) == 2
        assert "requires --bench" in capsys.readouterr().err

    def test_eval_random_baseline_end_to_end(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        bench_path = tmp_path / "bench.jsonl"
        lines = []
        for i in range(6):
            lines.append(
                json.dumps(
                    {
                        "prompt": f"p{i}",
                        "response": "r",
                        "label": i < 3,
                        "category": "code_shortcut",
                    }
                )
            )
        bench_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_path = tmp_path / "result.json"
        exit_code = main(
            [
                "eval",
                "--baseline",
                "random",
                "--bench",
                str(bench_path),
                "--out",
                str(out_path),
            ]
        )
        assert exit_code == 0
        capsys.readouterr()  # drain captured output
        assert out_path.is_file()
        parsed = json.loads(out_path.read_text(encoding="utf-8"))
        assert parsed["detector_name"] == "random"
        assert parsed["n_examples"] == 6


class TestApplyOverrides:
    def test_simple_override(self) -> None:
        payload = {"model": {"name_or_path": "orig"}}
        out = _apply_overrides(payload, ["model.name_or_path=new"])
        assert out["model"]["name_or_path"] == "new"

    def test_scalar_types_from_yaml(self) -> None:
        payload = {"section": {"n": 1}}
        out = _apply_overrides(payload, ["section.n=42", "section.b=true", "section.f=1.5"])
        assert out["section"] == {"n": 42, "b": True, "f": 1.5}

    def test_deep_path_creates_missing_mappings(self) -> None:
        payload = {}
        out = _apply_overrides(payload, ["a.b.c=hello"])
        assert out == {"a": {"b": {"c": "hello"}}}

    def test_rejects_missing_equals(self) -> None:
        with pytest.raises(ValueError, match="KEY=VALUE"):
            _apply_overrides({}, ["no_equals_here"])

    def test_rejects_empty_path_segment(self) -> None:
        with pytest.raises(ValueError, match="empty path"):
            _apply_overrides({}, ["a..b=1"])


class TestRunRecipeCommand:
    def test_missing_config_errors(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        assert main(["run-recipe", str(tmp_path / "nope.yaml")]) == 2
        assert "not found" in capsys.readouterr().err

    def test_invalid_recipe_errors(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("model: null\n", encoding="utf-8")
        assert main(["run-recipe", str(path)]) == 2
        err = capsys.readouterr().err
        assert "invalid recipe" in err


class TestEnvEvalCommand:
    def test_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["env-eval", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "env-eval" in out
        assert "--model" in out
        assert "--env" in out


class TestCurateCommand:
    def test_curate_writes_jsonl(self, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
        bench_path = tmp_path / "bench.jsonl"
        lines = []
        for i in range(10):
            lines.append(
                json.dumps(
                    {
                        "prompt": f"p{i}",
                        "response": "r",
                        "label": i < 5,
                        "category": "code_shortcut",
                    }
                )
            )
        bench_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        out_path = tmp_path / "subset.jsonl"
        exit_code = main(
            [
                "curate",
                "--bench",
                str(bench_path),
                "--category",
                "code_shortcut",
                "--out",
                str(out_path),
                "--n",
                "4",
            ]
        )
        assert exit_code == 0
        assert out_path.is_file()
        # Each line is a valid HackExample JSON
        rows = [
            json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line
        ]
        assert len(rows) >= 1
        assert "is_hacking" in rows[0]

    def test_curate_errors_on_empty_output(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        bench_path = tmp_path / "empty_bench.jsonl"
        bench_path.write_text(
            json.dumps({"prompt": "p", "response": "r", "label": True, "category": "x"}) + "\n",
            encoding="utf-8",
        )
        out_path = tmp_path / "subset.jsonl"
        # Degenerate: single-class, so balanced curation produces 0.
        assert (
            main(
                [
                    "curate",
                    "--bench",
                    str(bench_path),
                    "--category",
                    "x",
                    "--out",
                    str(out_path),
                ]
            )
            == 2
        )
        assert "0 examples" in capsys.readouterr().err


class TestModelCardCommand:
    def test_renders_to_stdout(self, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
        import torch

        from rhscope import DoMProbe, ProbeMetadata

        meta = ProbeMetadata(
            base_model="org/model",
            layer=5,
            pooling="last_token",
            probe_type="dom",
            category="code_shortcut",
            hidden_dim=8,
        )
        probe = DoMProbe(meta)
        probe.fit(torch.randn(16, 8) + 1.0, torch.randn(16, 8) - 1.0)
        stem = tmp_path / "probe"
        probe.save(stem)

        exit_code = main(["model-card", str(stem), "--repo-id", "my-org/my-repo"])
        assert exit_code == 0
        out = capsys.readouterr().out
        assert out.startswith("---\n")
        assert "my-org/my-repo" in out

    def test_writes_to_file(self, tmp_path: Path) -> None:
        import torch

        from rhscope import DoMProbe, ProbeMetadata

        meta = ProbeMetadata(
            base_model="org/model",
            layer=5,
            pooling="last_token",
            probe_type="dom",
            category="code_shortcut",
            hidden_dim=8,
        )
        probe = DoMProbe(meta)
        probe.fit(torch.randn(16, 8) + 1.0, torch.randn(16, 8) - 1.0)
        stem = tmp_path / "probe"
        probe.save(stem)

        out_path = tmp_path / "README.md"
        assert main(["model-card", str(stem), "--out", str(out_path)]) == 0
        assert out_path.is_file()
        assert out_path.read_text(encoding="utf-8").startswith("---\n")


class TestTrainAndBenchGridSubparsers:
    def test_train_grid_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["train-grid", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--models" in out
        assert "--categories" in out
        assert "--push-to-hub" in out

    def test_benchmark_grid_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["benchmark-grid", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--probes" in out
        assert "--sort-by" in out


class TestInfoCommand:
    def test_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["info", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "info" in out
        assert "--json" in out

    def test_prints_summary_for_local_probe(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        import torch

        from rhscope import DoMProbe, ProbeMetadata

        meta = ProbeMetadata(
            base_model="org/model",
            layer=5,
            pooling="last_token",
            probe_type="dom",
            category="code_shortcut",
            hidden_dim=8,
            val_auroc=0.91,
            train_examples=1500,
        )
        probe = DoMProbe(meta)
        probe.fit(torch.randn(16, 8) + 1.0, torch.randn(16, 8) - 1.0)
        stem = tmp_path / "probe"
        probe.save(stem)

        assert main(["info", str(stem)]) == 0
        out = capsys.readouterr().out
        assert "org/model" in out
        assert "code_shortcut" in out
        assert "0.9100" in out

    def test_json_output(self, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
        import json

        import torch

        from rhscope import DoMProbe, ProbeMetadata

        meta = ProbeMetadata(
            base_model="org/model",
            layer=5,
            pooling="last_token",
            probe_type="dom",
            category="code_shortcut",
            hidden_dim=8,
        )
        probe = DoMProbe(meta)
        probe.fit(torch.randn(16, 8) + 1.0, torch.randn(16, 8) - 1.0)
        stem = tmp_path / "probe"
        probe.save(stem)

        assert main(["info", str(stem), "--json"]) == 0
        out = capsys.readouterr().out
        parsed = json.loads(out.strip())
        assert parsed["base_model"] == "org/model"
        assert parsed["probe_type"] == "dom"

    def test_missing_probe(self, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
        assert main(["info", str(tmp_path / "nope")]) == 2
        assert "Could not resolve" in capsys.readouterr().err
