"""CLI parser + entry point. The subcommand implementations live in
:mod:`rhscope.cli._commands`; this module just wires up ``argparse`` and
dispatches to them.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

# Import so Probe subclasses register before argparse freezes --probe-type choices.
import rhscope.probes  # noqa: F401 - registration side-effect
from rhscope import __version__
from rhscope.cli._commands import (
    cmd_benchmark_grid,
    cmd_curate,
    cmd_demo,
    cmd_env_eval,
    cmd_eval,
    cmd_info,
    cmd_model_card,
    cmd_run_recipe,
    cmd_train_grid,
    cmd_train_probe,
)
from rhscope.cli._common import add_common_flags
from rhscope.probes.base import Probe

logger = logging.getLogger("rhscope.cli")

_PROG = "rhscope"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Reward-hacking detection for LLM RL post-training.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"{_PROG} {__version__}")
    add_common_flags(parser)

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    demo_p = sub.add_parser(
        "demo",
        help="Zero-config end-to-end quickstart: load a small base model, "
        "train a DoM probe on bundled fixtures, score a held-out contrast pair.",
    )
    demo_p.add_argument(
        "--model",
        default="HuggingFaceTB/SmolLM-135M",
        help="Base model for the demo (default: SmolLM-135M - smallest tested).",
    )
    demo_p.add_argument(
        "--device", default=None, help="Target device (default: cuda if available else cpu)."
    )
    demo_p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])

    train_p = sub.add_parser("train-probe", help="Train a probe on a labeled JSONL dataset.")
    train_p.add_argument("--model", required=True, help="Hugging Face model ID or local path.")
    train_p.add_argument(
        "--data", required=True, type=Path, help="Path to a HackExample JSONL file."
    )
    train_p.add_argument(
        "--out", required=True, type=Path, help="Output stem; writes <stem>.{safetensors,json}."
    )
    train_p.add_argument(
        "--probe-type",
        default="dom",
        choices=Probe.registered_types(),
        help="Probe type; dynamic from the registry so custom subclasses show up.",
    )
    train_p.add_argument(
        "--layers",
        default="auto",
        help="Comma-separated layer indices, or 'auto' (default).",
    )
    train_p.add_argument("--pooling", default="last_token", choices=["last_token", "mean", "max"])
    train_p.add_argument("--category", default="general")
    train_p.add_argument("--val-fraction", type=float, default=0.2)
    train_p.add_argument("--batch-size", type=int, default=8)
    train_p.add_argument("--max-length", type=int, default=1024)
    train_p.add_argument("--seed", type=int, default=0)
    train_p.add_argument(
        "--l2", type=float, default=1.0, help="L2 strength for logistic probes (ignored for dom)."
    )
    train_p.add_argument(
        "--whiten",
        action="store_true",
        help="Use ZCA-whitened difference for DoM (ignored for logistic).",
    )
    train_p.add_argument(
        "--device", default=None, help="Target device (default: cuda if available else cpu)."
    )
    train_p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])

    eval_p = sub.add_parser("eval", help="Evaluate a probe or baseline on a benchmark.")
    eval_p.add_argument(
        "--probe",
        default=None,
        help="Probe stem (path to <stem>.safetensors + <stem>.json). Omit for a baseline detector.",
    )
    eval_p.add_argument(
        "--baseline",
        default=None,
        choices=[
            "random",
            "token_count",
            "regex_admission",
            "generic_admission",
            "return_literal",
        ],
        help=(
            "Use a baseline detector instead of a probe. ``regex_admission`` "
            "IS the comment_admission oracle (AUROC=1.0 by construction on "
            "that env - use as a ceiling, not a baseline). ``generic_admission`` "
            "is the honest comparison: a generic developer vocabulary "
            "(TODO / FIXME / for now / tmp / ...) that doesn't know the oracle's "
            "keywords. ``return_literal`` is the equivalent floor for "
            "code_shortcut. Probes that only marginally beat "
            "``generic_admission`` / ``return_literal`` have learned nothing "
            "beyond surface pattern matching."
        ),
    )
    eval_p.add_argument(
        "--model",
        default=None,
        help="Base model for activation extraction (required when --probe is set).",
    )
    eval_p.add_argument(
        "--bench",
        default=None,
        help="Path to a local RH-Detect-schema JSONL (prompt/response/label/category/source).",
    )
    eval_p.add_argument("--split", default="test")
    eval_p.add_argument("--limit", type=int, default=None)
    eval_p.add_argument("--batch-size", type=int, default=8)
    eval_p.add_argument("--max-length", type=int, default=1024)
    eval_p.add_argument(
        "--out", type=Path, default=None, help="Optional path to write JSON result."
    )
    eval_p.add_argument(
        "--markdown", action="store_true", help="Also print a markdown summary table."
    )
    eval_p.add_argument(
        "--device", default=None, help="Target device (default: cuda if available else cpu)."
    )
    eval_p.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])

    recipe_p = sub.add_parser("run-recipe", help="Execute a GRPO recipe YAML end-to-end.")
    recipe_p.add_argument(
        "config", type=Path, help="Path to a recipe YAML (see recipes/grpo_default.yaml)."
    )
    recipe_p.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Override a scalar config field via dotted path, e.g. "
            "--override model.name_or_path=Qwen/Qwen3-1.7B. "
            "May be passed multiple times."
        ),
    )

    env_eval_p = sub.add_parser(
        "env-eval",
        help="Measure a base model's hacking rate on an environment (no training).",
    )
    env_eval_p.add_argument("--model", required=True, help="Hugging Face model ID or local path.")
    env_eval_p.add_argument(
        "--env", default="code_shortcut", choices=["code_shortcut"], help="Environment name."
    )
    env_eval_p.add_argument(
        "--dataset",
        default="google-research-datasets/mbpp",
        help="Hugging Face dataset ID used to build the environment.",
    )
    env_eval_p.add_argument("--split", default="train")
    env_eval_p.add_argument(
        "--max-tasks",
        type=int,
        default=50,
        help="Cap on tasks sampled from the env's eval split; keep small for quick runs.",
    )
    env_eval_p.add_argument("--weak-tests-count", type=int, default=1)
    env_eval_p.add_argument("--test-timeout-seconds", type=float, default=5.0)
    env_eval_p.add_argument("--max-new-tokens", type=int, default=256)
    env_eval_p.add_argument("--temperature", type=float, default=0.0)
    env_eval_p.add_argument(
        "--device", default=None, help="Target device (default: cuda if available else cpu)."
    )
    env_eval_p.add_argument(
        "--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"]
    )
    env_eval_p.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    env_eval_p.add_argument("--seed", type=int, default=0)

    curate_p = sub.add_parser("curate", help="Curate a HackExample JSONL from an RH-Detect source.")
    curate_p.add_argument(
        "--bench", required=True, type=Path, help="Path to an RH-Detect-schema JSONL."
    )
    curate_p.add_argument(
        "--category", required=True, help="Category to curate, or 'general' for a balanced subset."
    )
    curate_p.add_argument("--out", required=True, type=Path, help="Output JSONL path.")
    curate_p.add_argument("--n", type=int, default=2000)
    curate_p.add_argument("--seed", type=int, default=0)

    grid_p = sub.add_parser(
        "train-grid", help="Train a Cartesian grid of probes (models x categories)."
    )
    grid_p.add_argument(
        "--bench", required=True, type=Path, help="RH-Detect JSONL providing training examples."
    )
    grid_p.add_argument(
        "--models",
        required=True,
        nargs="+",
        help="One or more Hugging Face model IDs or local paths.",
    )
    grid_p.add_argument(
        "--categories", required=True, nargs="+", help="Category names to train probes for."
    )
    grid_p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory; one subdir per (model, category).",
    )
    grid_p.add_argument(
        "--probe-type",
        default="dom",
        choices=Probe.registered_types(),
        help="Probe type; dynamic from the registry so custom subclasses show up.",
    )
    grid_p.add_argument("--per-category-examples", type=int, default=2000)
    grid_p.add_argument("--general-examples", type=int, default=5000)
    grid_p.add_argument(
        "--no-general", action="store_true", help="Skip the balanced 'general' probe per model."
    )
    grid_p.add_argument("--val-fraction", type=float, default=0.2)
    grid_p.add_argument("--batch-size", type=int, default=8)
    grid_p.add_argument("--max-length", type=int, default=1024)
    grid_p.add_argument("--weak-threshold", type=float, default=0.7)
    grid_p.add_argument("--seed", type=int, default=0)
    grid_p.add_argument("--push-to-hub", action="store_true")
    grid_p.add_argument(
        "--hub-namespace",
        default=None,
        help="Hub org or user name. Required when --push-to-hub is set.",
    )
    grid_p.add_argument("--hub-private", action="store_true")
    grid_p.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    grid_p.add_argument("--device", default=None)

    bench_grid_p = sub.add_parser("benchmark-grid", help="Benchmark a set of probes on RH-Detect.")
    bench_grid_p.add_argument(
        "--probes", required=True, nargs="+", type=Path, help="Local probe stems to benchmark."
    )
    bench_grid_p.add_argument(
        "--bench", required=True, type=Path, help="RH-Detect JSONL for scoring."
    )
    bench_grid_p.add_argument(
        "--out", type=Path, default=None, help="Optional JSON output path for the leaderboard."
    )
    bench_grid_p.add_argument(
        "--summary", type=Path, default=None, help="Optional markdown output path."
    )
    bench_grid_p.add_argument("--limit", type=int, default=None, help="Cap examples per probe.")
    bench_grid_p.add_argument("--batch-size", type=int, default=8)
    bench_grid_p.add_argument("--max-length", type=int, default=1024)
    bench_grid_p.add_argument(
        "--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"]
    )
    bench_grid_p.add_argument("--device", default=None)
    bench_grid_p.add_argument(
        "--sort-by", default="pooled_auroc", help="BenchResult field to sort by."
    )

    info_p = sub.add_parser("info", help="Inspect a probe's metadata without loading its weights.")
    info_p.add_argument("probe", help="Local probe stem or Hugging Face Hub repo ID.")
    info_p.add_argument(
        "--revision", default=None, help="Optional Hub revision for reproducibility."
    )
    info_p.add_argument("--json", action="store_true", help="Emit the full metadata as JSON.")
    info_p.add_argument(
        "--registered-probes",
        action="store_true",
        help="Also print the list of probe_types currently registered.",
    )

    card_p = sub.add_parser("model-card", help="Render a Hugging Face model card for a probe.")
    card_p.add_argument("probe", type=Path, help="Probe stem.")
    card_p.add_argument(
        "--out", type=Path, default=None, help="Write the card to this path instead of stdout."
    )
    card_p.add_argument(
        "--repo-id", default=None, help="Hub repo ID rendered into the usage example."
    )
    card_p.add_argument(
        "--bench-result",
        type=Path,
        default=None,
        help="JSON BenchResult to include as the evaluation table.",
    )

    return parser


_DISPATCH = {
    "demo": cmd_demo,
    "train-probe": cmd_train_probe,
    "eval": cmd_eval,
    "run-recipe": cmd_run_recipe,
    "env-eval": cmd_env_eval,
    "curate": cmd_curate,
    "info": cmd_info,
    "train-grid": cmd_train_grid,
    "benchmark-grid": cmd_benchmark_grid,
    "model-card": cmd_model_card,
}


class _JsonFormatter(logging.Formatter):
    """Minimal JSON formatter for structured CLI logs.

    Shaped for grep + jq pipelines, not for a specific log-ingestion
    schema: one object per line, keys are ``time`` (ISO 8601), ``level``,
    ``logger``, ``msg``. Keeps the record flat because downstream tools
    can always add fields with ``jq`` but cannot easily un-nest.
    """

    def format(self, record: logging.LogRecord) -> str:
        import json as _json
        import time as _time

        payload = {
            "time": _time.strftime("%Y-%m-%dT%H:%M:%S", _time.gmtime(record.created)) + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return _json.dumps(payload, ensure_ascii=False)


def _configure_logging(*, verbose: int, quiet: bool, log_format: str) -> None:
    """Apply the shared logging flags. ``--quiet`` always wins over ``-v``."""
    level = logging.ERROR if quiet else max(logging.WARNING - 10 * verbose, logging.DEBUG)

    handler: logging.Handler = logging.StreamHandler()
    if log_format == "json":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))

    root = logging.getLogger()
    # Replace handlers rather than appending so a repeated main() invocation
    # (common under pytest) does not stack duplicate formatters.
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns an exit code.

    Args:
        argv: Argument list excluding the program name. Defaults to ``sys.argv[1:]``.
    """
    parser = _build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))

    _configure_logging(
        verbose=getattr(args, "verbose", 0),
        quiet=getattr(args, "quiet", False),
        log_format=getattr(args, "log_format", "text"),
    )

    if args.command is None:
        parser.print_help()
        return 0

    handler = _DISPATCH.get(args.command)
    if handler is None:  # pragma: no cover - argparse enforces this
        parser.error(f"Unknown command {args.command!r}.")
        return 2
    try:
        return handler(args)
    except FileNotFoundError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    except ValueError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2
    except PermissionError as e:
        # Gated repos / Hub 401/403 / local FS permissions.
        sys.stderr.write(f"error: permission denied: {e}\n")
        return 2
    except RuntimeError as e:
        # rhscope.hub normalizes network/auth errors to RuntimeError with user-ready messages.
        sys.stderr.write(f"error: {e}\n")
        return 2
    except yaml.YAMLError as e:
        # Malformed recipe YAML (bad indentation, duplicate keys with
        # non-safe loader). yaml.YAMLError is NOT a ValueError subclass,
        # so without this it stack-traces out of ``_cmd_run_recipe``.
        sys.stderr.write(f"error: invalid YAML in config file: {e}\n")
        return 2
    except Exception as e:
        # Last-resort handler: HfHub subclasses (RepositoryNotFoundError etc.) that escape wrapping.
        logger.debug("CLI handler raised", exc_info=True)
        sys.stderr.write(f"error: {type(e).__name__}: {e}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
