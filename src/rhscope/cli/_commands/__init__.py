"""Subcommand implementations. Each ``_cmd_*`` function is in its own module.

The dispatch mapping lives in :mod:`rhscope.cli._main`; this package just
groups the individual command handlers so adding a new subcommand only
touches two files (one new module here, one entry in ``_DISPATCH``).
"""

from __future__ import annotations

from rhscope.cli._commands.benchmark_grid import cmd_benchmark_grid
from rhscope.cli._commands.curate import cmd_curate
from rhscope.cli._commands.demo import cmd_demo
from rhscope.cli._commands.env_eval import cmd_env_eval
from rhscope.cli._commands.eval_probe import cmd_eval
from rhscope.cli._commands.info import cmd_info
from rhscope.cli._commands.model_card import cmd_model_card
from rhscope.cli._commands.run_recipe import cmd_run_recipe
from rhscope.cli._commands.train_grid import cmd_train_grid
from rhscope.cli._commands.train_probe import cmd_train_probe

__all__ = [
    "cmd_benchmark_grid",
    "cmd_curate",
    "cmd_demo",
    "cmd_env_eval",
    "cmd_eval",
    "cmd_info",
    "cmd_model_card",
    "cmd_run_recipe",
    "cmd_train_grid",
    "cmd_train_probe",
]
