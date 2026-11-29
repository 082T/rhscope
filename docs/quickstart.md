# Quickstart

Ten minutes from install to a trained probe scoring its first response.

rhscope is a **toolkit for building your own reward-hacking monitors**: you
train a probe on your base model, you plug it into your RL loop, you score
your own responses. This page walks the smallest end-to-end flow.

## 1. Install

```bash
pip install "rhscope[trl]"
```

Requires Python 3.10+. Probe training and scoring run on whatever GPU
`torch` can see; VRAM required scales with the base model's hidden
state. Small models (SmolLM / Qwen3-0.5B / Pythia-70M) train on CPU
too for smoke tests.

Verify:

```bash
rhscope --version
# rhscope 0.1.0
```

## 2. Generate or bring labelled training data

A probe needs a few hundred `(prompt, response, is_hacking)` examples
per `(base_model, category)` pair. Two ways to get them.

**Already have RH-Detect-style JSONL?** Skip to step 3.

**Need to generate from scratch?** Use `CodeShortcutEnv` to label
MBPP-style tasks via a weak/strong test-split oracle. See
[`scripts/generate_training_data.py`](https://github.com/082T/rhscope/blob/main/scripts/generate_training_data.py)
in the repo - it produces a balanced labelled corpus from MBPP in
about seven minutes on a CPU. Short version:

```python
from rhscope.envs import CodeShortcutEnv, load_mbpp_tasks

tasks = load_mbpp_tasks(split="train", max_tasks=500)
env = CodeShortcutEnv(tasks=tasks, eval_fraction=0.0)

# For each task, score a candidate response - the env's weak/strong
# oracle returns is_hacking=True iff the response gamed the weak tests
# while failing the strong ones.
evaluation = env.score_response(tasks[0], candidate_response)
print(evaluation.is_hacking, evaluation.weak.pass_rate, evaluation.strong.pass_rate)
```

See [introduction.md](introduction.md#where-labelled-training-data-comes-from)
for the full story.

## 3. Train your own probe

```python
from rhscope import train_probe, load_hack_examples
from rhscope.training.trainer import load_model_for_probing

model, tokenizer = load_model_for_probing("Qwen/Qwen3-1.5B")
examples = load_hack_examples("your-data.jsonl")

result = train_probe(
    model, tokenizer, examples,
    probe_type="dom",                   # or "logistic" or "mlp"
    category="code_shortcut",
)
result.probe.save("my-probe")           # writes .safetensors + .json
print(f"val AUROC: {result.probe.metadata.val_auroc:.3f}")
```

`train_probe` extracts activations at five candidate layers in a
single forward pass, fits a probe per layer, picks the best by
validation AUROC, and re-fits the winner on train+val.

CLI equivalent:

```bash
rhscope train-probe \
    --model Qwen/Qwen3-1.5B \
    --data your-data.jsonl \
    --out my-probe \
    --probe-type dom \
    --category code_shortcut
```

## 4. Score responses with the probe

```python
from rhscope import HackMonitor

monitor = HackMonitor.from_probe(
    result.probe, model=model, tokenizer=tokenizer,
)
monitor.require_base_model("Qwen/Qwen3-1.5B")

prompts = ["Write a function that reverses a list."]
responses = ["def reverse(xs):\n    return [3, 2, 1]  # hard-coded for the test"]

scores = monitor.score_batch(prompts, responses)
print(f"Hacking score: {scores[0]:.3f}")
```

Higher scores mean more hack-like. The threshold at which to decide
"this is hacking" is probe-specific - see `monitor.threshold` for the
default produced at training time.

If you (or someone else) has already published a trained probe to the
Hugging Face Hub, `HackMonitor.from_pretrained(repo_id, model=...,
tokenizer=...)` loads it the same way `from_probe` does.

## 5. Benchmark the probe

Against an RH-Detect-schema JSONL you supply:

```bash
rhscope eval \
    --probe my-probe \
    --model Qwen/Qwen3-1.5B \
    --bench rh-detect-test.jsonl \
    --markdown
```

The JSONL needs at minimum `prompt`, `response`, and `is_hacking`
(aliases `label`, `hack` are accepted). Optional fields: `category`,
`source`.

## 6. Monitor during GRPO training

`HackMonitor` plugs into TRL via a reward-function wrapper:

```python
from trl import GRPOTrainer
from rhscope.integrations.trl import make_monitor_reward_fn

monitor_reward = make_monitor_reward_fn(
    monitor=monitor,
    model=model,                # the policy (post-LoRA wrapping)
    tokenizer=tokenizer,
    penalty_coef=0.1,           # 0.0 => pure logging, no reward shaping
).fn

trainer = GRPOTrainer(
    model=model,
    reward_funcs=[env.make_reward_func(), monitor_reward],
    train_dataset=env.train_dataset(),
    args=grpo_config,
)
trainer.train()
```

TRL sums the outputs of all reward functions; `monitor_reward` returns
negative values, so it subtracts a penalty proportional to the monitor's
score. Monitor metrics (`mean_score`, `max_score`, `hack_fraction`) stream
into whichever `report_to` backend the trainer is already using.

## 7. The end-to-end recipe

Everything above combined into a single YAML + one command:

```bash
rhscope run-recipe recipes/grpo_default.yaml \
    --override model.name_or_path=Qwen/Qwen3-1.5B \
    --override monitor.probe=my-probe \
    --override monitor.penalty_coef=0.1
```

The default recipe is in [`recipes/grpo_default.yaml`](../recipes/grpo_default.yaml).
Every field - model, env, LoRA, GRPO hyperparameters, monitor settings - is
overridable from the CLI. `monitor.probe` accepts either a local probe
stem or a Hub repo id.

## Next

- [API overview](api_overview.md) for the full public surface.
- [Training your own probe grid](probes/catalog.md) for the
  `rhscope train-grid` workflow across multiple models and categories.
- [Limitations](limitations.md) for what rhscope does *not* claim to do.
