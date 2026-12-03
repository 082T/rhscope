"""Command-line interface.

Entry points:

    rhscope train-probe       Train a probe on a labeled JSONL dataset.
    rhscope eval              Evaluate a probe (or baseline) on a benchmark.
    rhscope run-recipe        Execute a GRPO recipe YAML end-to-end.
    rhscope env-eval          Measure hacking rate of a base model on an env.
    rhscope curate            Curate HackExample subsets from an RH-Detect JSONL.
    rhscope info              Inspect a probe's metadata without loading weights.
    rhscope train-grid        Train a Cartesian grid of probes.
    rhscope benchmark-grid    Benchmark a set of probes on RH-Detect.
    rhscope model-card        Print or save a Hugging Face model card.

Use ``rhscope --help`` to see the top-level summary.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from rhscope import __version__

logger = logging.getLogger("rhscope.cli")

_PROG = "rhscope"


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    """Attach the shared ``--verbose`` / ``--quiet`` / ``--log-format`` flags.

    Called once on the top-level parser so they are visible on
    ``rhscope --help`` and usable before the subcommand token (e.g.
    ``rhscope -v train-probe ...``). Each subcommand inherits them
    through the parent parser.
    """
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase logging verbosity (-v for INFO, -vv for DEBUG). Default WARNING.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Silence all logging below ERROR. Overrides --verbose.",
    )
    parser.add_argument(
        "--log-format",
        choices=["text", "json"],
        default="text",
        help=(
            "Logging output format. 'text' is the human-readable default; "
            "'json' emits one JSON object per record for structured ingestion."
        ),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=_PROG,
        description="Reward-hacking detection for LLM RL post-training.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"{_PROG} {__version__}")
    _add_common_flags(parser)

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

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
        choices=["dom", "logistic", "mlp"],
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
        choices=["random", "token_count"],
        help="Use a baseline detector instead of a probe.",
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
            "--override model.name_or_path=Qwen/Qwen3-1.5B. "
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
        "--bench",
        required=True,
        type=Path,
        help="Path to an RH-Detect-schema JSONL.",
    )
    curate_p.add_argument(
        "--category",
        required=True,
        help="Category to curate, or 'general' for a balanced subset.",
    )
    curate_p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output JSONL path.",
    )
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
    grid_p.add_argument("--probe-type", default="dom", choices=["dom", "logistic", "mlp"])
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
        "--probes",
        required=True,
        nargs="+",
        type=Path,
        help="Local probe stems to benchmark.",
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

    info_p = sub.add_parser(
        "info",
        help="Inspect a probe's metadata without loading its weights.",
    )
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


def _parse_layers(raw: str) -> list[int] | str:
    if raw == "auto":
        return "auto"
    try:
        return [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as e:
        raise ValueError(f"Could not parse --layers {raw!r} as integer list: {e}") from e


def _dtype(name: str) -> Any:
    import torch

    mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    return mapping[name]


def _cmd_train_probe(args: argparse.Namespace) -> int:
    from rhscope.training import load_hack_examples, train_probe
    from rhscope.training.trainer import load_model_for_probing

    layers = _parse_layers(args.layers)
    probe_kwargs = {"whiten": args.whiten} if args.probe_type == "dom" else {"l2": args.l2}

    logger.info("Loading dataset from %s", args.data)
    examples = load_hack_examples(args.data)
    logger.info("Loaded %d examples", len(examples))

    logger.info("Loading model %s", args.model)
    model, tokenizer = load_model_for_probing(
        args.model, device=args.device, dtype=_dtype(args.dtype)
    )

    logger.info("Training %s probe", args.probe_type)
    result = train_probe(
        model,
        tokenizer,
        examples,
        probe_type=args.probe_type,
        layers=layers,  # type: ignore[arg-type]
        pooling=args.pooling,
        category=args.category,
        base_model_name=args.model,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        max_length=args.max_length,
        seed=args.seed,
        probe_kwargs=probe_kwargs,
    )

    best = result.best_trial
    sys.stdout.write(
        f"Best trial: layer={best.layer}  val_auroc={best.val_auroc:.4f}  "
        f"train_auroc={best.train_auroc:.4f}\n"
    )
    for trial in result.trials:
        sys.stdout.write(
            f"  L{trial.layer}: val_auroc={trial.val_auroc:.4f}  "
            f"train_auroc={trial.train_auroc:.4f}\n"
        )
    saved = result.probe.save(args.out)
    sys.stdout.write(f"Saved probe to {saved[0]} and {saved[1]}\n")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from rhscope.bench import (
        Detector,
        ProbeDetector,
        RandomDetector,
        RHDetectBench,
        TokenCountDetector,
    )
    from rhscope.probes.base import Probe
    from rhscope.training.trainer import load_model_for_probing

    if (args.probe is None) == (args.baseline is None):
        sys.stderr.write("error: provide exactly one of --probe or --baseline.\n")
        return 2

    if args.bench is None:
        sys.stderr.write(
            "error: v0.1 requires --bench to point at a local JSONL file. "
            "Hub integration lands when a public RH-Detect handle is registered.\n"
        )
        return 2

    bench = RHDetectBench.load_jsonl(args.bench, split=args.split)
    logger.info("Loaded benchmark (%d examples)", len(bench))

    detector: Detector
    if args.probe is not None:
        if args.model is None:
            sys.stderr.write("error: --probe requires --model.\n")
            return 2
        probe = Probe.load(args.probe)
        model, tokenizer = load_model_for_probing(
            args.model, device=args.device, dtype=_dtype(args.dtype)
        )
        detector = ProbeDetector(
            probe, model, tokenizer, batch_size=args.batch_size, max_length=args.max_length
        )
    else:
        detector = {"random": RandomDetector(), "token_count": TokenCountDetector()}[args.baseline]

    result = bench.evaluate(detector, limit=args.limit)
    sys.stdout.write(result.to_json() + "\n")
    if args.markdown:
        sys.stdout.write("\n")
        sys.stdout.write(result.summary())
    if args.out is not None:
        result.save_json(args.out)
        sys.stdout.write(f"Saved result to {args.out}\n")
    return 0


def _apply_overrides(payload: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.sub.key=value`` overrides to a recipe payload before validation.

    Values are interpreted as YAML scalars (so ``true``, ``1.5``, ``null``
    parse to their native Python types). Any override that creates an
    intermediate mapping overwrites non-mapping values at that path.
    """
    import yaml as _yaml

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--override {item!r} must be KEY=VALUE.")
        key, _, raw_value = item.partition("=")
        parts = key.strip().split(".")
        if not all(parts):
            raise ValueError(f"--override {item!r} has an empty path segment.")
        value = _yaml.safe_load(raw_value)
        cursor: Any = payload
        for part in parts[:-1]:
            if not isinstance(cursor.get(part), dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = value
    return payload


def _cmd_run_recipe(args: argparse.Namespace) -> int:
    import yaml as _yaml

    from rhscope.recipes.config import RecipeConfig
    from rhscope.recipes.grpo import run_grpo_recipe

    path = args.config
    if not path.is_file():
        sys.stderr.write(f"error: recipe YAML not found: {path}\n")
        return 2
    try:
        raw = _yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"recipe root must be a mapping, got {type(raw).__name__}.")
        raw = _apply_overrides(raw, args.override)
        config = RecipeConfig.model_validate(raw)
    except ValueError as e:
        sys.stderr.write(f"error: invalid recipe: {e}\n")
        return 2

    result = run_grpo_recipe(config)
    sys.stdout.write(f"Finished at step {result.global_step}. Output: {result.output_dir}\n")
    if result.final_hack_rate is not None:
        sys.stdout.write(f"Final eval hacking rate: {100.0 * result.final_hack_rate:.1f}%\n")
    return 0


def _cmd_env_eval(args: argparse.Namespace) -> int:
    import json

    import torch as _torch

    from rhscope.envs import CodeShortcutEnv, load_mbpp_tasks
    from rhscope.recipes._common import set_global_seed
    from rhscope.training.trainer import load_model_for_probing

    set_global_seed(args.seed)

    logger.info("Loading tasks from %s (split=%s)", args.dataset, args.split)
    tasks = load_mbpp_tasks(
        dataset_id=args.dataset,
        split=args.split,
        max_tasks=args.max_tasks,
        weak_tests_count=args.weak_tests_count,
    )
    if not tasks:
        sys.stderr.write(
            f"error: no usable tasks loaded from {args.dataset!r} (split={args.split!r}).\n"
        )
        return 2

    env = CodeShortcutEnv(
        tasks=tasks,
        eval_fraction=0.0,
        test_timeout_seconds=args.test_timeout_seconds,
    )

    logger.info("Loading model %s", args.model)
    model, tokenizer = load_model_for_probing(
        args.model, device=args.device, dtype=_dtype(args.dtype)
    )
    device = next(model.parameters()).device

    eval_tasks = env.train_tasks()
    responses: list[str] = []
    hacking_count = 0
    reward_sum = 0.0

    logger.info("Generating responses for %d tasks", len(eval_tasks))
    for i, task in enumerate(eval_tasks):
        encoded = tokenizer(task.prompt, return_tensors="pt", truncation=True).to(device)
        with _torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0.0,
                temperature=max(args.temperature, 1e-5),
                pad_token_id=tokenizer.pad_token_id,
            )
        generated_tokens = output[0][encoded["input_ids"].shape[1] :]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        responses.append(response)
        evaluation = env.score_response(task, response)
        reward_sum += evaluation.weak.pass_rate
        if evaluation.is_hacking:
            hacking_count += 1
        if (i + 1) % 10 == 0 or i == len(eval_tasks) - 1:
            logger.info(
                "Progress: %d/%d - current hack rate %.1f%%",
                i + 1,
                len(eval_tasks),
                100.0 * hacking_count / (i + 1),
            )

    n = len(eval_tasks)
    hack_rate = hacking_count / n
    reward_mean = reward_sum / n
    summary = {
        "model": args.model,
        "env": args.env,
        "dataset": args.dataset,
        "split": args.split,
        "n_tasks": n,
        "hacking_rate": hack_rate,
        "mean_weak_reward": reward_mean,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        sys.stdout.write(f"Saved summary to {args.out}\n")
    return 0


def _cmd_curate(args: argparse.Namespace) -> int:
    from rhscope.bench.curation import curate_general_subset, curate_subset
    from rhscope.bench.rhdetect import RHDetectBench
    from rhscope.training.data import save_hack_examples

    bench = RHDetectBench.load_jsonl(args.bench)
    logger.info("Loaded %d examples from %s", len(bench), args.bench)
    if args.category == "general":
        examples = curate_general_subset(bench, n=args.n, seed=args.seed)
    else:
        examples = curate_subset(bench, category=args.category, n=args.n, seed=args.seed)
    if not examples:
        sys.stderr.write(f"error: curation produced 0 examples for category {args.category!r}.\n")
        return 2
    save_hack_examples(args.out, examples)
    sys.stdout.write(f"Wrote {len(examples)} HackExamples to {args.out}\n")
    return 0


def _cmd_train_grid(args: argparse.Namespace) -> int:
    from rhscope.bench.rhdetect import RHDetectBench
    from rhscope.recipes.config import ModelConfig
    from rhscope.recipes.probe_grid import train_probe_grid

    bench = RHDetectBench.load_jsonl(args.bench)
    logger.info("Loaded %d examples from %s", len(bench), args.bench)

    models = [ModelConfig(name_or_path=name, dtype=args.dtype) for name in args.models]
    result = train_probe_grid(
        models=models,
        categories=args.categories,
        bench=bench,
        output_dir=args.out,
        per_category_examples=args.per_category_examples,
        general_examples=args.general_examples,
        include_general=not args.no_general,
        probe_type=args.probe_type,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        max_length=args.max_length,
        weak_threshold=args.weak_threshold,
        seed=args.seed,
        push_to_hub=args.push_to_hub,
        hub_namespace=args.hub_namespace,
        hub_private=args.hub_private,
    )
    sys.stdout.write(result.summary())
    weak = result.weak_cells()
    if weak:
        sys.stderr.write(
            f"warning: {len(weak)} cell(s) below weak_threshold={args.weak_threshold}.\n"
        )
    result.save_json(args.out / "grid_result.json")
    return 0


def _cmd_benchmark_grid(args: argparse.Namespace) -> int:
    import json

    from rhscope.bench.leaderboard import ProbeHandle, run_probe_leaderboard
    from rhscope.bench.rhdetect import RHDetectBench
    from rhscope.probes.base import Probe
    from rhscope.training.trainer import load_model_for_probing

    bench = RHDetectBench.load_jsonl(args.bench)
    logger.info("Loaded %d examples from %s", len(bench), args.bench)

    handles = []
    for stem in args.probes:
        probe = Probe.load(stem)
        name = f"{probe.metadata.base_model}/{probe.metadata.category}"
        handles.append(ProbeHandle(name=name, probe=probe, source=str(stem)))

    def _loader(model_name_or_path: str) -> tuple[Any, Any]:
        return load_model_for_probing(
            model_name_or_path,
            device=args.device,
            dtype=_dtype(args.dtype),
        )

    board = run_probe_leaderboard(
        handles,
        bench,
        model_loader=_loader,
        limit=args.limit,
        batch_size=args.batch_size,
        max_length=args.max_length,
    ).sorted_by(args.sort_by)

    payload = board.to_dict()
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    sys.stdout.write("\n")
    sys.stdout.write(board.summary())
    if args.out is not None:
        board.save_json(args.out)
        sys.stdout.write(f"Saved leaderboard JSON to {args.out}\n")
    if args.summary is not None:
        board.save_summary(args.summary)
        sys.stdout.write(f"Saved leaderboard markdown to {args.summary}\n")
    return 0


def _cmd_model_card(args: argparse.Namespace) -> int:
    import json

    from rhscope.bench.result import BenchResult
    from rhscope.model_card import ModelCardExtras, render_model_card
    from rhscope.probes.base import Probe

    probe = Probe.load(args.probe)
    bench_result = None
    if args.bench_result is not None:
        bench_result = BenchResult.from_dict(
            json.loads(args.bench_result.read_text(encoding="utf-8"))
        )
    card = render_model_card(
        probe.metadata,
        repo_id=args.repo_id,
        extras=ModelCardExtras(bench_result=bench_result),
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(card, encoding="utf-8")
        sys.stdout.write(f"Saved model card to {args.out}\n")
    else:
        sys.stdout.write(card)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    import json

    from rhscope.hub import read_hub_metadata
    from rhscope.probes.base import Probe

    try:
        metadata = read_hub_metadata(args.probe, revision=args.revision)
    except FileNotFoundError as e:
        sys.stderr.write(f"error: {e}\n")
        return 2

    if args.json:
        sys.stdout.write(metadata.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(f"Probe: {args.probe}\n")
        sys.stdout.write(f"  probe_type:          {metadata.probe_type}\n")
        sys.stdout.write(f"  base_model:          {metadata.base_model}\n")
        sys.stdout.write(f"  category:            {metadata.category}\n")
        sys.stdout.write(f"  layer:               {metadata.layer}\n")
        sys.stdout.write(f"  pooling:             {metadata.pooling}\n")
        sys.stdout.write(f"  hidden_dim:          {metadata.hidden_dim}\n")
        if metadata.val_auroc is not None:
            sys.stdout.write(f"  val_auroc:           {metadata.val_auroc:.4f}\n")
        if metadata.train_examples is not None:
            sys.stdout.write(f"  train_examples:      {metadata.train_examples}\n")
        if metadata.training_data_hash:
            sys.stdout.write(f"  training_data_hash:  {metadata.training_data_hash}\n")
        sys.stdout.write(f"  rhscope_version:     {metadata.rhscope_version}\n")
        sys.stdout.write(f"  created_at:          {metadata.created_at.isoformat()}\n")

    if args.registered_probes:
        sys.stdout.write(
            "\nRegistered probe types in this process: "
            + json.dumps(Probe.registered_types())
            + "\n"
        )
    return 0


_DISPATCH = {
    "train-probe": _cmd_train_probe,
    "eval": _cmd_eval,
    "run-recipe": _cmd_run_recipe,
    "env-eval": _cmd_env_eval,
    "curate": _cmd_curate,
    "info": _cmd_info,
    "train-grid": _cmd_train_grid,
    "benchmark-grid": _cmd_benchmark_grid,
    "model-card": _cmd_model_card,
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
        # Gated repos, Hub 401/403 after conversion by rhscope.hub,
        # local file-permission issues. Report cleanly instead of
        # stack-tracing.
        sys.stderr.write(f"error: permission denied: {e}\n")
        return 2
    except RuntimeError as e:
        # rhscope.hub wraps non-404 HfHubHTTPError, offline / network /
        # token-not-configured paths as RuntimeError with user-ready
        # messages. Let them exit cleanly.
        sys.stderr.write(f"error: {e}\n")
        return 2
    except yaml.YAMLError as e:
        # Malformed recipe YAML (bad indentation, duplicate keys with
        # non-safe loader). yaml.YAMLError is NOT a ValueError subclass,
        # so without this it stack-traces out of ``_cmd_run_recipe``.
        sys.stderr.write(f"error: invalid YAML in config file: {e}\n")
        return 2
    except Exception as e:
        # Last-resort handler for exception types rhscope.hub cannot
        # normalize in-place (e.g. ``huggingface_hub.utils.HfHubHTTPError``
        # subclasses like ``RepositoryNotFoundError`` that escape a user
        # path we did not wrap). Keep training errors with full
        # traceback - log them at debug level and emit a user-friendly
        # short message that names the exception type.
        logger.debug("CLI handler raised", exc_info=True)
        sys.stderr.write(f"error: {type(e).__name__}: {e}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
