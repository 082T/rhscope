"""``rhscope info`` - inspect a probe's metadata without loading its weights."""

from __future__ import annotations

import argparse
import sys


def cmd_info(args: argparse.Namespace) -> int:
    """Print the metadata that accompanies a probe stem (local or Hub)."""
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
