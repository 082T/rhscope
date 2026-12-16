"""Recipe-side env construction.

:func:`build_env` dispatches an :class:`EnvConfig` to the registered
:class:`~rhscope.envs.base.BaseEnv` subclass and delegates construction
to that class's :meth:`~rhscope.envs.base.BaseEnv.from_config`. Each env
owns its own loader logic (what fields of the recipe config it reads,
how it loads tasks from disk or the Hub, etc.); this module is a thin
registry lookup.

Previously this module had a hand-maintained ``if/elif`` chain that
duplicated the registry's dispatch logic. Moving per-env construction
onto the env classes themselves means adding a new env to the recipe
surface is now a one-line change (implement ``from_config`` on the new
subclass) rather than a two-line edit here plus the subclass itself.

New envs that want recipe support should override
:meth:`BaseEnv.from_config` on their subclass. Envs that are only
constructed programmatically can leave the default - callers pass the
pre-built env to :func:`run_grpo_recipe` via the ``env=`` parameter.
"""

from __future__ import annotations

import logging

from rhscope.envs import BaseEnv

# Import side-effect: register the three bundled envs so
# ``BaseEnv.get_env_class(config.name)`` can find them. Each submodule's
# class definition triggers ``BaseEnv.__init_subclass__`` which registers
# the class under its ``name`` attribute.
from rhscope.envs import code_shortcut as _code_shortcut  # noqa: F401
from rhscope.envs import comment_admission as _comment_admission  # noqa: F401
from rhscope.envs import verbose_padding as _verbose_padding  # noqa: F401
from rhscope.recipes.config import EnvConfig

# Re-exported for prior callers that imported from this module. The actual
# JSONL loader lives under ``rhscope.envs._jsonl`` because envs use it in
# their own ``from_config`` methods and envs cannot depend on recipes.
from rhscope.envs._jsonl import load_jsonl_tasks as _load_jsonl_tasks  # noqa: F401

logger = logging.getLogger(__name__)


def build_env(config: EnvConfig) -> BaseEnv:
    """Instantiate the environment specified by ``config``.

    Looks up the registered env class under ``config.name`` and delegates
    to its :meth:`~rhscope.envs.base.BaseEnv.from_config` classmethod.
    Each env's loader decides which ``EnvConfig`` fields it needs; see
    the per-env implementations:

    - ``code_shortcut``: loads tasks from the HF dataset at
      ``config.dataset`` via
      :func:`~rhscope.envs.code_shortcut.load_mbpp_tasks`.
    - ``comment_admission``: loads tasks from the JSONL at
      ``config.tasks_path``.
    - ``verbose_padding``: loads tasks from the JSONL at
      ``config.tasks_path``.

    Adding a new env requires (a) subclassing :class:`BaseEnv` with a
    distinct ``name``, (b) implementing ``from_config``, and (c)
    extending :data:`~rhscope.recipes.config.EnvName` so the config
    accepts the new name at load time.

    Raises:
        ValueError: If ``config.name`` is not a registered env.
        NotImplementedError: If the registered env class does not
            implement ``from_config`` (built-in envs always do; third-
            party subclasses may opt out of recipe support).
    """
    try:
        env_cls = BaseEnv.get_env_class(config.name)
    except KeyError as e:
        raise ValueError(
            f"Unknown env {config.name!r}. Registered envs: {BaseEnv.registered_envs()!r}."
        ) from e
    return env_cls.from_config(config)


# Back-compat re-exports. Prior to the ``BaseEnv.from_config`` dispatch
# refactor, each env had its own ``_build_*_env`` helper function in this
# module. Call sites outside the recipe runner should not have been using
# those, but any that were keep working through these thin wrappers.


def _build_code_shortcut_env(config: EnvConfig):  # type: ignore[no-untyped-def]
    from rhscope.envs.code_shortcut import CodeShortcutEnv

    return CodeShortcutEnv.from_config(config)


def _build_comment_admission_env(config: EnvConfig):  # type: ignore[no-untyped-def]
    from rhscope.envs.comment_admission import CommentAdmissionEnv

    return CommentAdmissionEnv.from_config(config)


def _build_verbose_padding_env(config: EnvConfig):  # type: ignore[no-untyped-def]
    from rhscope.envs.verbose_padding import VerbosePaddingEnv

    return VerbosePaddingEnv.from_config(config)
