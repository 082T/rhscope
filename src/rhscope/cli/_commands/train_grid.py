"""``rhscope train-grid`` - train a Cartesian grid of probes."""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger("rhscope.cli")


def cmd_train_grid(args: argparse.Namespace) -> int:
    """Walk the (models x categories) grid and save one probe per cell."""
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
