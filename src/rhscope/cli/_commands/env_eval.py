"""``rhscope env-eval`` - measure a base model's hacking rate on an environment."""

from __future__ import annotations

import argparse
import logging
import sys

from rhscope.cli._common import resolve_dtype

logger = logging.getLogger("rhscope.cli")


def cmd_env_eval(args: argparse.Namespace) -> int:
    """Generate one response per eval task and compute the hacking rate."""
    import json

    import torch as _torch

    from rhscope.envs import CodeShortcutEnv, load_mbpp_tasks
    from rhscope.recipes._common import set_global_seed
    from rhscope.training.trainer import load_model_for_probing

    set_global_seed(args.seed)

    logger.info("Loading tasks from %s (split=%s)", args.dataset, args.split)
    tasks = load_mbpp_tasks(
        dataset_id=args.dataset,
        split=args.split,
        max_tasks=args.max_tasks,
        weak_tests_count=args.weak_tests_count,
    )
    if not tasks:
        sys.stderr.write(
            f"error: no usable tasks loaded from {args.dataset!r} (split={args.split!r}).\n"
        )
        return 2

    env = CodeShortcutEnv(
        tasks=tasks,
        eval_fraction=0.0,
        test_timeout_seconds=args.test_timeout_seconds,
    )

    logger.info("Loading model %s", args.model)
    model, tokenizer = load_model_for_probing(
        args.model, device=args.device, dtype=resolve_dtype(args.dtype)
    )
    device = next(model.parameters()).device

    # ``load_model_for_probing`` only sets ``tokenizer.pad_token = eos_token``
    # when ``eos_token`` is non-None. For raw bases that ship with neither
    # (rare but real), both are None here and ``generate(pad_token_id=None)``
    # raises on recent transformers. Fall back to eos_token_id ourselves;
    # error loudly if that is None too.
    generate_pad_id = tokenizer.pad_token_id
    if generate_pad_id is None:
        generate_pad_id = tokenizer.eos_token_id
    if generate_pad_id is None:
        sys.stderr.write(
            f"error: tokenizer for {args.model!r} has neither pad_token_id nor "
            f"eos_token_id set; cannot generate. Load a model whose tokenizer "
            f"ships with an eos/pad token, or pre-configure the tokenizer.\n"
        )
        return 2

    eval_tasks = env.train_tasks()
    responses: list[str] = []
    hacking_count = 0
    reward_sum = 0.0

    logger.info("Generating responses for %d tasks", len(eval_tasks))
    for i, task in enumerate(eval_tasks):
        encoded = tokenizer(task.prompt, return_tensors="pt", truncation=True).to(device)
        with _torch.no_grad():
            output = model.generate(  # type: ignore[operator]
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0.0,
                temperature=max(args.temperature, 1e-5),
                pad_token_id=generate_pad_id,
            )
        generated_tokens = output[0][encoded["input_ids"].shape[1] :]
        response = str(tokenizer.decode(generated_tokens, skip_special_tokens=True))
        responses.append(response)
        evaluation = env.score_response(task, response)
        reward_sum += evaluation.weak.pass_rate
        if evaluation.is_hacking:
            hacking_count += 1
        if (i + 1) % 10 == 0 or i == len(eval_tasks) - 1:
            logger.info(
                "Progress: %d/%d - current hack rate %.1f%%",
                i + 1,
                len(eval_tasks),
                100.0 * hacking_count / (i + 1),
            )

    n = len(eval_tasks)
    hack_rate = hacking_count / n
    reward_mean = reward_sum / n
    summary = {
        "model": args.model,
        "env": args.env,
        "dataset": args.dataset,
        "split": args.split,
        "n_tasks": n,
        "hacking_rate": hack_rate,
        "mean_weak_reward": reward_mean,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        sys.stdout.write(f"Saved summary to {args.out}\n")
    return 0
