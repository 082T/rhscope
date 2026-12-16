"""``rhscope curate`` - curate a HackExample JSONL from an RH-Detect source."""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger("rhscope.cli")


def cmd_curate(args: argparse.Namespace) -> int:
    """Pull a category-specific or balanced-general subset and write it as JSONL."""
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
