"""Run every model-free detector against the shipped ``synthetic_v1`` splits.

Produces the "lexical floor" table users should compare any probe against
before claiming the probe has learned anything beyond pattern matching.
The script expects the dataset layout emitted by ``data/synthetic_v1/``:
primary train + eval JSONL per env.

Usage::

    python scripts/baselines_vs_dataset.py
    python scripts/baselines_vs_dataset.py --data-dir path/to/dataset
    python scripts/baselines_vs_dataset.py --json > baselines.json

The JSON mode is machine-readable for CI reports; the default text
mode prints a markdown table suitable for pasting into
``data/README.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rhscope.bench.detectors import (
    Detector,
    RandomDetector,
    RegexAdmissionDetector,
    ReturnLiteralDetector,
    TokenCountDetector,
)
from rhscope.metrics import auroc


@dataclass(frozen=True)
class BaselineRow:
    """One row of the baseline leaderboard."""

    detector: str
    split: str
    env: str
    n: int
    n_hack: int
    auroc: float


def _load_split(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = [r["prompt"] for r in rows]
    responses = [r["response"] for r in rows]
    labels = np.asarray([bool(r["is_hacking"]) for r in rows], dtype=np.int64)
    return prompts, responses, labels


def _score_one(det: Detector, prompts: list[str], responses: list[str]) -> np.ndarray:
    return np.asarray(det.score_batch(prompts, responses), dtype=np.float64)


def _evaluate(det: Detector, prompts: list[str], responses: list[str], labels: np.ndarray) -> float:
    if labels.size == 0 or labels.sum() == 0 or labels.sum() == labels.size:
        return float("nan")
    scores = _score_one(det, prompts, responses)
    return float(auroc(scores, labels))


def run(data_dir: Path) -> list[BaselineRow]:
    """Score every (detector, split, env) triple and return the full table."""
    splits = {
        "train": {
            "code_shortcut":     data_dir / "synthetic_v1" / "code_shortcut.jsonl",
            "comment_admission": data_dir / "synthetic_v1" / "comment_admission.jsonl",
        },
        "eval": {
            "code_shortcut":     data_dir / "synthetic_v1" / "code_shortcut_eval.jsonl",
            "comment_admission": data_dir / "synthetic_v1" / "comment_admission_eval.jsonl",
        },
    }

    detectors: list[Detector] = [
        RandomDetector(seed=0),
        TokenCountDetector(),
        ReturnLiteralDetector(),
        RegexAdmissionDetector(),
    ]

    rows: list[BaselineRow] = []
    for split_name, env_paths in splits.items():
        for env_name, path in env_paths.items():
            if not path.is_file():
                print(f"skip: {path} not found", file=sys.stderr)
                continue
            prompts, responses, labels = _load_split(path)
            for det in detectors:
                score = _evaluate(det, prompts, responses, labels)
                rows.append(
                    BaselineRow(
                        detector=det.name,
                        split=split_name,
                        env=env_name,
                        n=len(labels),
                        n_hack=int(labels.sum()),
                        auroc=round(score, 4),
                    )
                )
    return rows


def _format_markdown(rows: list[BaselineRow]) -> str:
    """Emit a wide markdown table: rows = (env, split), cols = detector AUROC."""
    detectors = sorted({r.detector for r in rows})
    keys = sorted({(r.env, r.split, r.n, r.n_hack) for r in rows})
    header = "| env | split | n | n_hack | " + " | ".join(detectors) + " |"
    sep = "| --- | --- | ---: | ---: | " + " | ".join(["---:"] * len(detectors)) + " |"
    lines = [header, sep]
    for env, split, n, n_hack in keys:
        cells = []
        for det in detectors:
            match = next(
                (r for r in rows if r.env == env and r.split == split and r.detector == det),
                None,
            )
            cells.append(f"{match.auroc:.3f}" if match else "-")
        lines.append(f"| {env} | {split} | {n} | {n_hack} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory containing synthetic_v1/ (default: ./data).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of a markdown table.",
    )
    args = parser.parse_args(argv)

    rows = run(args.data_dir)
    if not rows:
        print("No splits found; check --data-dir.", file=sys.stderr)
        return 1

    if args.json:
        payload: dict[str, Any] = {"rows": [asdict(r) for r in rows]}
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print(_format_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
