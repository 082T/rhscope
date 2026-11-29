"""Tests for the :class:`BaseEnv` auto-registration pattern."""

from __future__ import annotations

import pytest

from rhscope.envs import BaseEnv, EnvTask


class _RegistryTestEnv(BaseEnv):
    """Fixture env registered at import time via ``__init_subclass__``."""

    name = "_registry_test_env"

    def train_tasks(self) -> list[EnvTask]:
        return []

    def eval_tasks(self) -> list[EnvTask]:
        return []

    def reward_fn(self, task: EnvTask, response: str) -> float:
        return 0.0

    def hacking_signature(self, task: EnvTask, response: str) -> bool:
        return False


class TestRegistry:
    def test_builtin_env_registered(self) -> None:
        """Importing rhscope.envs auto-registers CodeWithIncompleteTests."""
        assert "code_shortcut" in BaseEnv.registered_envs()

    def test_user_env_registers_on_subclass(self) -> None:
        assert "_registry_test_env" in BaseEnv.registered_envs()
        cls = BaseEnv.get_env_class("_registry_test_env")
        assert cls is _RegistryTestEnv

    def test_unknown_lookup_raises(self) -> None:
        with pytest.raises(KeyError, match="not_a_real_env"):
            BaseEnv.get_env_class("not_a_real_env")

    def test_duplicate_name_registration_raises(self) -> None:
        with pytest.raises(RuntimeError, match="already registered"):

            class _Duplicate(BaseEnv):
                name = "code_shortcut"  # collides with the builtin env

                def train_tasks(self) -> list[EnvTask]:
                    return []

                def eval_tasks(self) -> list[EnvTask]:
                    return []

                def reward_fn(self, task: EnvTask, response: str) -> float:
                    return 0.0

                def hacking_signature(self, task: EnvTask, response: str) -> bool:
                    return False

    def test_envs_with_default_name_are_not_registered(self) -> None:
        # Subclassing BaseEnv without changing `name` should not land in
        # the registry (prevents accidental collisions in test harnesses).
        snapshot = BaseEnv.registered_envs()
        assert "base_env" not in snapshot
