"""Command-line interface for rhscope.

Entry points:

    rhscope demo              Zero-config end-to-end quickstart.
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

Package layout:

    :mod:`rhscope.cli._main`      - parser definition, ``main()`` entry point,
                                    logging setup.
    :mod:`rhscope.cli._common`    - shared helpers (argparse flags, layer /
                                    dtype parsing, YAML override application).
    :mod:`rhscope.cli._commands`  - one subcommand implementation per module.
"""

from __future__ import annotations

from rhscope.cli._common import (
    _apply_overrides,
    _parse_layers,
    apply_overrides,
    parse_layers,
    resolve_dtype,
)
from rhscope.cli._main import _build_parser, _configure_logging, main

__all__ = [
    "_apply_overrides",
    "_build_parser",
    "_configure_logging",
    "_parse_layers",
    "apply_overrides",
    "main",
    "parse_layers",
    "resolve_dtype",
]
