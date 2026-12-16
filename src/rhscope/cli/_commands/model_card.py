"""``rhscope model-card`` - render a Hugging Face model card for a probe."""

from __future__ import annotations

import argparse
import sys


def cmd_model_card(args: argparse.Namespace) -> int:
    """Produce a model card and either print it or write it to ``args.out``."""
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
