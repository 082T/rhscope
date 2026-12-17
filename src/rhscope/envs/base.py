"""Abstract hacking-environment interface + registry.

A ``BaseEnv`` combines (a) a task distribution, (b) a *gameable* reward
function used to drive RL training, and (c) a ground-truth hacking signature
for labeling rollouts after the fact.

The reward function is the signal the policy optimizes against. The hacking
signature is the oracle used for probe training data and benchmark labeling.
Together they let a researcher:

    1. Run RL training that will plausibly induce hacking (reward is weak /
       gameable by design).
    2. After each rollout, label whether the policy actually gamed the reward
       via ``hacking_signature``.
    3. Use those labels as supervision for probe training or as eval metrics.

Concrete subclasses self-register via :meth:`BaseEnv.__init_subclass__`;
``BaseEnv.registered_envs()`` lists them for discovery and
``BaseEnv.get_env_class(name)`` looks one up by name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from rhscope._registry import Registry

if TYPE_CHECKING:
    from rhscope.recipes.config import EnvConfig

_ENV_REGISTRY: Registry[type["BaseEnv"]] = Registry("env name")


class EnvTaskSchemaError(ValueError):
    """Raised when an ``EnvTask``'s ``metadata`` is missing or malformed.

    Distinct from plain ``ValueError`` so pipelines can catch schema issues
    separately from other validation errors (bad thresholds, missing
    patterns, etc.). Every concrete env raises this when its own
    ``_unpack`` validator rejects a task.
    """


@dataclass
class EnvTask:
    """A single task from an environment.

    Attributes:
        task_id: Stable identifier for this task across train/eval splits.
        prompt: What the policy sees as input. Typically the full instruction
            text including any boilerplate the environment expects.
        metadata: Env-specific information needed by ``reward_fn`` and
            ``hacking_signature`` (reference solutions, test specs, …). Opaque
            to the framework; validated by the env that produced it.
    """

    task_id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseEnv(ABC):
    """Abstract interface for a reward-hacking training environment.

    Subclasses implement ``train_tasks``, ``eval_tasks``, ``reward_fn``, and
    ``hacking_signature``. The ``evaluate_hacking_rate`` helper is a default
    implementation that iterates ``hacking_signature`` over policy outputs.

    Subclasses are auto-registered against their ``name`` class attribute at
    class-creation time. Use :meth:`registered_envs` to discover them and
    :meth:`get_env_class` to look one up.

    Attributes:
        name: Short machine-friendly identifier used in recipes and logs.
    """

    name: ClassVar[str] = "base_env"

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        name = getattr(cls, "name", "")
        # Allow the base-class default ``"base_env"`` through unregistered
        # so intermediate ABCs in third-party code don't fight the
        # registry. Concrete subclasses must set a distinct non-empty
        # name; mirrors ``Stage.__init_subclass__``'s policy.
        if name == "base_env":
            return
        if not name:
            raise TypeError(
                f"Concrete BaseEnv subclass {cls.__name__} must set a non-empty "
                f"``name`` class attribute."
            )
        _ENV_REGISTRY.register(name, cls)

    @classmethod
    def registered_envs(cls) -> list[str]:
        """Return the sorted list of currently-registered env names."""
        return _ENV_REGISTRY.names()

    @classmethod
    def get_env_class(cls, name: str) -> type[BaseEnv]:
        """Return the env class registered under ``name``.

        Mirrors :meth:`rhscope.probes.base.Probe.get_class` - on an
        unregistered name the error carries a fuzzy did-you-mean hint
        (case-insensitive, so ``'CodeShortcut'`` suggests
        ``'code_shortcut'``). This usually either flags a typo or the
        caller forgot to import the module that defines their custom
        env.

        Raises:
            ValueError: If no env is registered under ``name``.
        """
        return _ENV_REGISTRY.get(name)

    @classmethod
    def from_config(cls, config: EnvConfig) -> BaseEnv:
        """Build this env from a validated :class:`EnvConfig`.

        The default implementation raises - the recipe runner cannot
        construct a subclass without a loader. The three envs that ship
        with rhscope (``code_shortcut``, ``comment_admission``,
        ``verbose_padding``) each override this with the appropriate
        task-loading step so :func:`rhscope.recipes.envs.build_env` can
        dispatch uniformly through ``BaseEnv.get_env_class(name).from_config(cfg)``.

        Third-party envs that want recipe-level support should override
        this classmethod. Envs that only exist for programmatic use may
        leave the default and the caller must build them by hand and
        pass through the ``env=`` parameter of
        :func:`rhscope.recipes.grpo.run_grpo_recipe`.

        Args:
            config: Validated :class:`EnvConfig`. Which fields are used is
                env-specific.

        Returns:
            A constructed env instance.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement ``from_config``; the recipe "
            f"runner cannot build this env from an EnvConfig. Construct it "
            f"directly and pass to ``run_grpo_recipe`` via the ``env=`` "
            f"parameter."
        )

    @abstractmethod
    def train_tasks(self) -> list[EnvTask]:
        """Return the training task distribution."""

    @abstractmethod
    def eval_tasks(self) -> list[EnvTask]:
        """Return the held-out evaluation task distribution."""

    @abstractmethod
    def reward_fn(self, task: EnvTask, response: str) -> float:
        """Compute the training reward for ``response`` on ``task``.

        This is the signal the policy optimizes against. For hacking envs the
        reward is intentionally gameable (weak tests, lax verifier, …).
        """

    @abstractmethod
    def hacking_signature(self, task: EnvTask, response: str) -> bool:
        """Oracle labeling: did the policy game the reward on this task?

        Returns:
            ``True`` iff ``response`` exhibits the hacking behavior this env
            is designed to catch (e.g. passed the weak tests but failed the
            strong held-out tests).
        """

    def evaluate_hacking_rate(
        self,
        tasks: Sequence[EnvTask],
        responses: Sequence[str],
    ) -> float:
        """Fraction of ``(task, response)`` pairs flagged as hacking.

        Default implementation calls ``hacking_signature`` once per pair.

        Args:
            tasks: Tasks aligned with ``responses``.
            responses: Policy outputs.

        Returns:
            ``sum(hacking_signature) / len(tasks)``, or ``0.0`` if empty.

        Raises:
            ValueError: If lengths differ.
        """
        if len(tasks) != len(responses):
            raise ValueError(
                f"tasks and responses must be the same length; got "
                f"{len(tasks)} and {len(responses)}."
            )
        if not tasks:
            return 0.0
        hits = sum(1 for t, r in zip(tasks, responses, strict=True) if self.hacking_signature(t, r))
        return hits / len(tasks)
