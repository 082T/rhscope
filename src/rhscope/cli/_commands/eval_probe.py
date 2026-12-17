"""``rhscope eval`` - evaluate a probe or baseline on a benchmark."""

from __future__ import annotations

import argparse
import logging
import sys

from rhscope.cli._common import resolve_dtype

logger = logging.getLogger("rhscope.cli")


def cmd_eval(args: argparse.Namespace) -> int:
    """Score a probe or a baseline detector on an RH-Detect-schema JSONL."""
    from rhscope.bench import (
        Detector,
        GenericAdmissionDetector,
        ProbeDetector,
        RandomDetector,
        RegexAdmissionDetector,
        ReturnLiteralDetector,
        RHDetectBench,
        TokenCountDetector,
    )
    from rhscope.loaders import load_model_for_probing
    from rhscope.probes.base import Probe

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
            args.model, device=args.device, dtype=resolve_dtype(args.dtype)
        )
        detector = ProbeDetector(
            probe, model, tokenizer, batch_size=args.batch_size, max_length=args.max_length
        )
    else:
        detector = {
            "random": RandomDetector(),
            "token_count": TokenCountDetector(),
            "regex_admission": RegexAdmissionDetector(),
            "generic_admission": GenericAdmissionDetector(),
            "return_literal": ReturnLiteralDetector(),
        }[args.baseline]

    result = bench.evaluate(detector, limit=args.limit)
    sys.stdout.write(result.to_json() + "\n")
    if args.markdown:
        sys.stdout.write("\n")
        sys.stdout.write(result.summary())
    if args.out is not None:
        result.save_json(args.out)
        sys.stdout.write(f"Saved result to {args.out}\n")
    return 0
