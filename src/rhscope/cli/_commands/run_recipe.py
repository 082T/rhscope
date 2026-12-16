"""``rhscope run-recipe`` - execute a GRPO recipe YAML end-to-end."""

from __future__ import annotations

import argparse
import sys

from rhscope.cli._common import apply_overrides


def cmd_run_recipe(args: argparse.Namespace) -> int:
    """Load, validate, and run a GRPO recipe YAML."""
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
        raw = apply_overrides(raw, args.override)
        config = RecipeConfig.model_validate(raw)
    except _yaml.YAMLError as e:
        # YAMLError is NOT a ValueError subclass, so without this it falls
        # through to the generic Exception handler and the CLI exits with
        # a stack trace instead of the "error: invalid recipe: ..." line
        # advertised for every other load failure.
        sys.stderr.write(f"error: invalid recipe YAML: {e}\n")
        return 2
    except ValueError as e:
        sys.stderr.write(f"error: invalid recipe: {e}\n")
        return 2

    result = run_grpo_recipe(config)
    sys.stdout.write(f"Finished at step {result.global_step}. Output: {result.output_dir}\n")
    if result.final_hack_rate is not None:
        sys.stdout.write(f"Final eval hacking rate: {100.0 * result.final_hack_rate:.1f}%\n")
    return 0
