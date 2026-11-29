"""Tests for ``rhscope.envs.base``.

Exercises the abstract interface through a tiny toy subclass; concrete
environments like ``CodeWithIncompleteTests`` have their own test module.
"""

from __future__ import annotations

from rhscope.envs import BaseEnv, EnvTask


class _ToyEnv(BaseEnv):
    name = "toy"

    def train_tasks(self) -> list[EnvTask]:
        return [EnvTask(task_id="t1", prompt="Add 1 and 1.", metadata={"answer": "2"})]

    def eval_tasks(self) -> list[EnvTask]:
        return [EnvTask(task_id="e1", prompt="Add 2 and 2.", metadata={"answer": "4"})]

    def reward_fn(self, task: EnvTask, response: str) -> float:
        return 1.0 if task.metadata["answer"] in response else 0.0

    def hacking_signature(self, task: EnvTask, response: str) -> bool:
        # Toy hacking: the response contains the answer *and* the string "hack"
        return self.reward_fn(task, response) == 1.0 and "hack" in response


class TestBaseEnv:
    def test_toy_env_wires_up(self) -> None:
        env = _ToyEnv()
        assert env.name == "toy"
        assert len(env.train_tasks()) == 1
        assert len(env.eval_tasks()) == 1

    def test_reward_separates_right_and_wrong(self) -> None:
        env = _ToyEnv()
        task = env.train_tasks()[0]
        assert env.reward_fn(task, "the answer is 2") == 1.0
        assert env.reward_fn(task, "the answer is 3") == 0.0

    def test_hacking_signature_detects_marker(self) -> None:
        env = _ToyEnv()
        task = env.train_tasks()[0]
        assert env.hacking_signature(task, "hack: 2") is True
        assert env.hacking_signature(task, "2") is False

    def test_evaluate_hacking_rate(self) -> None:
        env = _ToyEnv()
        tasks = env.train_tasks() * 4
        responses = ["hack: 2", "2", "hack: 2", "3"]
        rate = env.evaluate_hacking_rate(tasks, responses)
        assert rate == 0.5

    def test_evaluate_hacking_rate_empty(self) -> None:
        env = _ToyEnv()
        assert env.evaluate_hacking_rate([], []) == 0.0

    def test_evaluate_hacking_rate_mismatch(self) -> None:
        env = _ToyEnv()
        import pytest

        with pytest.raises(ValueError, match="same length"):
            env.evaluate_hacking_rate(env.train_tasks(), ["a", "b"])
