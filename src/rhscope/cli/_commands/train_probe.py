"""``rhscope train-probe`` - train a probe on a labeled JSONL dataset."""

from __future__ import annotations

import argparse
import logging
import sys

from rhscope.cli._common import parse_layers, resolve_dtype

logger = logging.getLogger("rhscope.cli")


def cmd_train_probe(args: argparse.Namespace) -> int:
    """Train a probe on the labeled dataset at ``args.data`` and save to ``args.out``."""
    from rhscope.training import load_hack_examples, train_probe
    from rhscope.training.trainer import load_model_for_probing

    layers = parse_layers(args.layers)
    probe_kwargs = {"whiten": args.whiten} if args.probe_type == "dom" else {"l2": args.l2}

    logger.info("Loading dataset from %s", args.data)
    examples = load_hack_examples(args.data)
    logger.info("Loaded %d examples", len(examples))

    logger.info("Loading model %s", args.model)
    model, tokenizer = load_model_for_probing(
        args.model, device=args.device, dtype=resolve_dtype(args.dtype)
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
