"""``rhscope benchmark-grid`` - benchmark a set of probes on RH-Detect."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from rhscope.cli._common import resolve_dtype

logger = logging.getLogger("rhscope.cli")


def cmd_benchmark_grid(args: argparse.Namespace) -> int:
    """Run the probe leaderboard across the given probes and bench."""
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
            dtype=resolve_dtype(args.dtype),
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
