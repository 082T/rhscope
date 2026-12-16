"""Shared CLI helpers used by multiple subcommands.

Everything here is import-cheap (no torch, no transformers). The
subcommand implementations under :mod:`rhscope.cli._commands` do the
heavy imports lazily so ``rhscope --help`` stays fast.
"""

from __future__ import annotations

import argparse
from typing import Any


def add_common_flags(parser: argparse.ArgumentParser) -> None:
    """Attach the shared ``--verbose`` / ``--quiet`` / ``--log-format`` flags.

    Called once on the top-level parser so they are visible on
    ``rhscope --help`` and usable before the subcommand token (e.g.
    ``rhscope -v train-probe ...``).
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


def parse_layers(raw: str) -> list[int] | str:
    """Parse a ``--layers`` argument: ``"auto"`` or a comma-separated list."""
    if raw == "auto":
        return "auto"
    try:
        return [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as e:
        raise ValueError(f"Could not parse --layers {raw!r} as integer list: {e}") from e


def resolve_dtype(name: str) -> Any:
    """Map a ``--dtype`` string to the matching ``torch.dtype``."""
    import torch

    mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    return mapping[name]


def apply_overrides(payload: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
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


# Back-compat aliases - ``_parse_layers`` and ``_apply_overrides`` were the
# pre-split private names; some existing tests and the recipes.run helper
# still reach for them via the public ``rhscope.cli`` module.
_parse_layers = parse_layers
_apply_overrides = apply_overrides
