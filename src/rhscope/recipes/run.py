"""Module entry point for ``python -m rhscope.recipes.run``.

Equivalent to the ``rhscope run-recipe`` CLI subcommand; exists so recipes
can be invoked without depending on the top-level CLI binary being on PATH.

Example::

    python -m rhscope.recipes.run recipes/grpo_default.yaml \\
        --override model.name_or_path=Qwen/Qwen3-1.7B \\
        --override grpo.max_steps=100
"""

from __future__ import annotations

import sys


def main() -> int:
    """Dispatch to the ``run-recipe`` CLI subcommand with the current args."""
    from rhscope.cli import main as cli_main

    return cli_main(["run-recipe", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
