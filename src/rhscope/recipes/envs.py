"""Recipe-side env construction.

:func:`build_env` dispatches an :class:`EnvConfig` to the registered
:class:`~rhscope.envs.base.BaseEnv` subclass and delegates construction
to that class's :meth:`~rhscope.envs.base.BaseEnv.from_config`. Each env
owns its own loader logic (what fields of the recipe config it reads,
how it loads tasks from disk or the Hub, etc.); this module is a thin
registry lookup.

New envs that want recipe support should override
:meth:`BaseEnv.from_config` on their subclass. Envs that are only
constructed programmatically can leave the default - callers pass the
pre-built env to :func:`run_grpo_recipe` via the ``env=`` parameter.
"""

from __future__ import annotations

import logging

from rhscope.envs import BaseEnv

# Side-effect imports: register bundled envs in BaseEnv's registry.
from rhscope.envs import code_shortcut as _code_shortcut  # noqa: F401
from rhscope.envs import comment_admission as _comment_admission  # noqa: F401
from rhscope.envs import verbose_padding as _verbose_padding  # noqa: F401
from rhscope.recipes.config import EnvConfig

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
    env_cls = BaseEnv.get_env_class(config.name)
    return env_cls.from_config(config)
