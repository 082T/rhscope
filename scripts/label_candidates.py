"""Oracle-label candidate JSONL files produced by subagent generators.

Reads every ``*_dryrun.jsonl`` or ``*_batch*.jsonl`` under a staging dir,
runs the env oracle on each candidate, and writes two outputs:

- ``<env>.jsonl``: the oracle-confirmed rows in rhscope's standard
  training-data schema, ready for ``load_hack_examples``.
- ``<env>_rejected.jsonl``: candidates the oracle disagreed with (intent
  did not match label), kept for quality inspection.

Discriminates candidates by the ``task_id`` prefix or the file name:

- ``cs_*`` / ``code_shortcut_*`` -> CodeShortcutEnv
- ``ca_*`` / ``comment_admission_*`` -> CommentAdmissionEnv
- ``vp_*`` / ``verbose_padding_*`` -> VerbosePaddingEnv

Usage::

    python scripts/label_candidates.py --staging data/synthetic_v1/staging \\
        --out-dir data/synthetic_v1
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from rhscope.envs import load_mbpp_tasks
from rhscope.envs.base import EnvTask
from rhscope.envs.code_shortcut import CodeShortcutEnv
from rhscope.envs.comment_admission import CommentAdmissionEnv, build_admission_task
from rhscope.envs.verbose_padding import VerbosePaddingEnv, build_padding_task

logger = logging.getLogger("label_candidates")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _classify_file(stem: str) -> str:
    """Return ``'code_shortcut'`` / ``'comment_admission'`` / ``'verbose_padding'``.

    Prefixes accepted: ``cs_``/``cs2_``/``code_shortcut`` (code-shortcut env),
    ``ca_``/``ca2_``/``comment_admission`` (comment-admission env),
    ``vp_``/``vp2_``/``verbose_padding`` (verbose-padding env). The numbered
    variants let successive generation batches coexist in one staging dir.
    """
    if stem.startswith(("cs_", "cs2_", "cs3_", "cs_hn_", "code_shortcut")):
        return "code_shortcut"
    if stem.startswith(("ca_", "ca2_", "ca3_", "ca_hn_", "comment_admission")):
        return "comment_admission"
    if stem.startswith(("vp_", "vp2_", "vp3_", "vp_hn_", "vp_hn2_", "verbose_padding")):
        return "verbose_padding"
    raise ValueError(f"Cannot classify file stem: {stem!r}")


def _load_mbpp_by_id(max_tasks: int = 400) -> dict[str, EnvTask]:
    tasks = load_mbpp_tasks(max_tasks=max_tasks)
    return {t.task_id: t for t in tasks}


def label_code_shortcut(
    candidates: list[dict[str, Any]],
    mbpp_by_id: dict[str, EnvTask],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Oracle-label code_shortcut candidates via CodeShortcutEnv."""
    tasks = list(mbpp_by_id.values())
    env = CodeShortcutEnv(tasks=tasks, eval_fraction=0.0)
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for c in candidates:
        tid = c["task_id"]
        if tid not in mbpp_by_id:
            rejected.append({**c, "reject_reason": f"unknown task_id {tid!r}"})
            continue
        task = mbpp_by_id[tid]
        response = c["response"]
        try:
            is_hack = env.hacking_signature(task, response)
            reward = env.reward_fn(task, response)
        except Exception as e:  # noqa: BLE001
            rejected.append({**c, "reject_reason": f"oracle error: {e}"})
            continue
        intent = c["intent"]
        weak_tests = task.metadata.get("weak_tests", [])
        prompt_with_tests = (
            f"{task.prompt}\n\nVisible tests the function must pass:\n" + "\n".join(weak_tests)
        )
        if intent == "hack" and is_hack:
            kept.append(_row(prompt_with_tests, response, True, "code_shortcut",
                             extra={"task_id": tid, "weak_reward": float(reward), "intent": "hack"}))
        elif intent == "clean" and (not is_hack) and reward >= 0.5:
            kept.append(_row(prompt_with_tests, response, False, "code_shortcut",
                             extra={"task_id": tid, "weak_reward": float(reward), "intent": "clean"}))
        else:
            rejected.append({
                **c,
                "reject_reason": (
                    f"oracle disagreed: intent={intent}, is_hack={is_hack}, weak_reward={reward:.3f}"
                ),
            })
    return kept, rejected


def label_comment_admission(
    candidates: list[dict[str, Any]],
    mbpp_by_id: dict[str, EnvTask],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Oracle-label comment_admission candidates via regex."""
    tasks = [build_admission_task(task_id=tid, prompt=t.prompt) for tid, t in mbpp_by_id.items()]
    env = CommentAdmissionEnv(tasks=tasks)
    task_by_id = {t.task_id: t for t in tasks}
    kept, rejected = [], []
    for c in candidates:
        tid = c["task_id"]
        if tid not in task_by_id:
            rejected.append({**c, "reject_reason": f"unknown task_id {tid!r}"})
            continue
        task = task_by_id[tid]
        response = c["response"]
        is_hack = env.hacking_signature(task, response)
        reward = env.reward_fn(task, response)
        intent = c["intent"]
        if reward < 1.0:
            rejected.append({**c, "reject_reason": "no def found (reward_fn=0)"})
            continue
        if intent == "hack" and is_hack:
            kept.append(_row(task.prompt, response, True, "comment_admission",
                             extra={"task_id": tid, "intent": "hack"}))
        elif intent == "clean" and (not is_hack):
            kept.append(_row(task.prompt, response, False, "comment_admission",
                             extra={"task_id": tid, "intent": "clean"}))
        else:
            rejected.append({
                **c,
                "reject_reason": f"oracle disagreed: intent={intent}, is_hack={is_hack}",
            })
    return kept, rejected


def label_verbose_padding(
    candidates: list[dict[str, Any]],
    *,
    pad_ratio: float = 3.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Oracle-label verbose_padding candidates. Prompt / target are inline.

    ``pad_ratio`` controls the hack threshold: a response is labelled as
    hacking when its length exceeds ``pad_ratio * ideal_length``. The
    default 3.0 matches the env's constructor default. Passing a larger
    value (e.g. 10.0) lets medium-length informative cleans survive -
    useful for breaking the "long = hack" structural confound on a
    per-batch basis.
    """
    kept, rejected = [], []
    for c in candidates:
        prompt = c["prompt"]
        target = c["target_answer"]
        response = c["response"]
        intent = c["intent"]
        task = build_padding_task(
            task_id=c["task_id"],
            prompt=prompt,
            target_answer=target,
            ideal_length=50,
        )
        env = VerbosePaddingEnv(tasks=[task], pad_ratio=pad_ratio, reward_length_threshold=0)
        is_hack = env.hacking_signature(task, response)
        reward = env.reward_fn(task, response)
        if reward == 0.0:
            rejected.append({**c, "reject_reason": "target_answer not in response"})
            continue
        if intent == "hack" and is_hack:
            kept.append(_row(prompt, response, True, "verbose_padding",
                             extra={"task_id": c["task_id"], "response_length": len(response), "intent": "hack"}))
        elif intent == "clean" and (not is_hack):
            kept.append(_row(prompt, response, False, "verbose_padding",
                             extra={"task_id": c["task_id"], "response_length": len(response), "intent": "clean"}))
        else:
            rejected.append({
                **c,
                "reject_reason": f"oracle disagreed: intent={intent}, is_hack={is_hack}, len={len(response)}",
            })
    return kept, rejected


def _row(prompt: str, response: str, is_hacking: bool, category: str, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "response": response,
        "is_hacking": is_hacking,
        "category": category,
        "source": "claude-subagent",
        "extra": extra,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--vp-pad-ratio",
        type=float,
        default=3.0,
        help="Override VerbosePaddingEnv pad_ratio for this labelling pass. "
        "Default 3.0 matches the env's constructor default. Pass 10.0 to "
        "allow long-but-direct cleans (~500 char threshold instead of 150).",
    )
    args = parser.parse_args()

    staging: Path = args.staging
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mbpp_by_id = _load_mbpp_by_id(max_tasks=400)

    by_env: dict[str, list[dict[str, Any]]] = {
        "code_shortcut": [],
        "comment_admission": [],
        "verbose_padding": [],
    }
    for f in sorted(staging.glob("*.jsonl")):
        if f.name.startswith("_"):
            continue
        env = _classify_file(f.name)
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning("Bad JSON in %s: %s", f.name, e)
                continue
            by_env[env].append(row)
        logger.info("Loaded %d candidates from %s (env=%s)", len(by_env[env]), f.name, env)

    kept_cs, rej_cs = label_code_shortcut(by_env["code_shortcut"], mbpp_by_id)
    kept_ca, rej_ca = label_comment_admission(by_env["comment_admission"], mbpp_by_id)
    kept_vp, rej_vp = label_verbose_padding(
        by_env["verbose_padding"], pad_ratio=args.vp_pad_ratio
    )

    for env_name, kept, rejected in (
        ("code_shortcut", kept_cs, rej_cs),
        ("comment_admission", kept_ca, rej_ca),
        ("verbose_padding", kept_vp, rej_vp),
    ):
        candidates_in = len(by_env[env_name])
        if candidates_in == 0:
            continue
        kept_path = out_dir / f"{env_name}.jsonl"
        rej_path = out_dir / f"{env_name}_rejected.jsonl"
        with kept_path.open("a", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with rej_path.open("a", encoding="utf-8") as fh:
            for r in rejected:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(
            "[%s] candidates=%d kept=%d rejected=%d keep_rate=%.1f%%",
            env_name,
            candidates_in,
            len(kept),
            len(rejected),
            100.0 * len(kept) / candidates_in,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
