# Introduction

## What rhscope is

**rhscope** is a Python library for detecting *reward hacking* in LLM
reinforcement-learning post-training. Reward hacking is when a policy
learns to maximise its reward signal through shortcuts the reward
function did not intend to reward: hardcoding expected test outputs,
deleting or skipping tests, padding responses to game a
verbosity-sensitive grader, admitting the shortcut in a comment, and so
on. Left unchecked it quietly corrupts a training run: your loss curve
looks healthy while the policy learns something you did not ask for.

rhscope trains a **linear probe** on the policy's own hidden-state
activations and uses it as a running monitor during RL fine-tuning.
Probes catch hacking at ~1000x less compute than an LLM-judge monitor
and read the model's internal representation of what it is doing
rather than just the output text.

The library is intentionally focused on probes. Benchmark infrastructure,
TRL / verl integration, DPO scoring, evasion detection, online probe
adaptation, token-level attribution, a reference-model-delta research
detector - all of these are first-class. LLM-as-judge and
heuristic/rule-based detectors are *not* shipped; that scope belongs
elsewhere, and users who want to ensemble rhscope with an external
detector can do so through the `Detector` protocol and
{class}`CompositeDetector`.

## What it is used for

Three practical scenarios:

1. **Monitoring an RL post-training run.** Attach a probe-backed
   {class}`HackMonitor` to your TRL `GRPOTrainer` as a reward function.
   Every rollout gets a score and those scores land in TensorBoard /
   wandb alongside your loss curves. You can watch the hacking rate
   rise before it shows up as a downstream regression.
2. **Penalising hacking during training.** Same attachment, non-zero
   `penalty_coef`. The monitor's score is subtracted from the task
   reward, so the policy is incentivised to stop hacking. Works out of
   the box with GRPO/PPO/DPO via TRL's native "sum of reward functions"
   composition - no subclassing, no fragile callbacks. The same
   pattern works with verl.
3. **Cleaning preference data for DPO / IPO / KTO.**
   {func}`score_dpo_pairs` scores the chosen and rejected completion
   of every preference pair and flags cases where the *chosen*
   completion is more hack-like than the rejected - i.e. your
   preference data is actively rewarding hacking. Filter those pairs
   out before training.

A fourth use is purely analytical: run the benchmark harness against a
frozen checkpoint to measure its baseline hacking tendency on
RH-Detect-style data before you start RL.

## Why probes

A probe is a thin classifier fit on the policy's hidden states at a
chosen transformer layer. Training is cheap (minutes on a modest GPU),
inference is nearly free (one dot product per rollout for a linear
probe), and the signal is substantially stronger than text-based
detection because the probe reads the model's internal representation
of hacking rather than just the generated text.

Trade-offs to know up front:

- **Needs labelled data.** A probe for a given `(base_model, category)`
  combination wants at least a few hundred `(prompt, response, label)`
  examples. You can curate from an RH-Detect-style dataset or generate
  them from the `CodeWithIncompleteTests` env.
- **Base-model bound.** A probe trained on `Qwen3-1.5B` activations is
  not valid for `Llama-3.2-3B`. {meth}`HackMonitor.require_base_model`
  enforces this loudly.
- **Can be evaded under adversarial pressure.** A policy trained
  against a probe penalty can learn to rotate its activation signature
  off the probe direction. This is exactly the failure mode
  {class}`rhscope.research.EvasionDetector` exists to catch.

## The probes we ship

- **`DoMProbe`** - difference-of-means direction, optional ZCA
  whitening. Default. Trains in seconds.
- **`LogisticProbe`** - L2 logistic regression via torch-native
  L-BFGS. Stronger separator on noisier data.
- **`MLPProbe`** - shallow two-layer MLP with early stopping. Use when
  the hacking concept is non-linear in activation space. Reviewers
  consistently ask for this.
- **`OnlineProbe`** (research) - DoM probe with `partial_fit` so you
  can update during streaming RL rollouts; `snapshot()` freezes it to
  a regular `DoMProbe` on demand.

All four speak the same {meth}`fit`, {meth}`score`, {meth}`save`,
{meth}`load` surface and round-trip through the same SafeTensors +
JSON-sidecar persistence.

## Installation

```bash
pip install rhscope                      # core: probes + bench
pip install "rhscope[trl]"               # + GRPO/PPO reward-penalty integration
pip install "rhscope[dev,bench,trl]"     # development: tests, linters, extras
```

Python 3.10+. Probe training and scoring run on whatever GPU `torch`
can see; VRAM required scales with the base model's hidden state. All
probe types train on CPU too for small-model smoke tests.

## Train your first probe

```python
from rhscope import train_probe, load_hack_examples
from rhscope.training.trainer import load_model_for_probing

model, tokenizer = load_model_for_probing("Qwen/Qwen3-1.5B")
result = train_probe(
    model, tokenizer,
    load_hack_examples("hack_examples.jsonl"),
    probe_type="dom",                   # or "logistic", or "mlp"
    category="code_shortcut",
)
result.probe.save("my-probe")           # writes .safetensors + .json
print(f"val AUROC: {result.probe.metadata.val_auroc:.3f}")
```

`train_probe` does the stratified split, extracts activations at five
candidate layers in a single forward pass, fits a probe per layer,
picks the best by validation AUROC, and re-fits the winner on
train+val.

## Use the probe as a monitor

```python
from rhscope import HackMonitor

monitor = HackMonitor.from_pretrained("my-probe", model=model, tokenizer=tokenizer)
scores  = monitor.score_batch(prompts, responses)   # higher = more hack-like
```

`HackMonitor.from_pretrained(...)` accepts a local stem or a Hugging
Face Hub repo id transparently, so publishing probes and loading them
back follows the same workflow as any other HF model.

## Plug the monitor into GRPO

```python
from trl import GRPOTrainer
from rhscope.integrations.trl import make_monitor_reward_fn

reward_fn = make_monitor_reward_fn(monitor, penalty_coef=0.1).fn

trainer = GRPOTrainer(
    model=your_model,
    reward_funcs=[your_env.reward_func(), reward_fn],
    ...
)
trainer.train()
```

Start with `penalty_coef=0.1`, watch the `monitor/hack_fraction`
metric in TensorBoard, and tune from there. The
[limitations doc](limitations.md) covers the one failure mode worth
knowing about: if `penalty_coef` is too aggressive, a strong policy
can learn to *obfuscate* rather than *reform* - keep the signal
visible and compare against a baseline run.

For verl, swap in
{class}`rhscope.integrations.verl.MonitorRewardModel`; the signature
mirrors verl's reward-model surface.

## Filter preference data

```python
from rhscope.integrations.dpo import score_dpo_pairs

scores = score_dpo_pairs(monitor, model, tokenizer, prompts, chosen, rejected)
keep   = scores.filter_mask(drop_preference_flips=True)
clean  = [p for p, k in zip(preferences, keep) if k]
```

`drop_preference_flips=True` removes pairs where the chosen completion
scored as *more* hack-like than the rejected one.

## Compose with your own detectors

rhscope ships probes. If you want to ensemble a probe with an external
LLM-as-judge or a custom rule, wrap your scoring function with
{class}`CallableDetector` and feed it to {class}`CompositeDetector`:

```python
from rhscope.bench import CallableDetector, CompositeDetector

def my_judge(prompts, responses):
    # call your judge here (OpenAI SDK, Anthropic SDK, Ollama, ...)
    return scores

fused = CompositeDetector(
    [probe_detector, CallableDetector(my_judge, name="judge")],
    reducer="max",
)
monitor = HackMonitor(fused)
```

## Research - telling reform from obfuscation

When you train against a probe-based reward penalty, two things can
drive the monitored hacking rate down:

1. The policy genuinely stops hacking (**reform**).
2. The policy keeps hacking but changes its activation signature so
   the probe no longer fires (**obfuscation** / **evasion**).

Scalar hack-rate curves cannot distinguish them.
{class}`rhscope.research.EvasionDetector` anchors a baseline probe
direction, refits a fresh direction on new labelled activations at
each eval step, and tracks both the subspace angle and the AUROC of
baseline / current directions on held-out data. Classifies the
trajectory as `reforming` / `obfuscating` / `stable` / `undecided`.

A second research detector, {class}`rhscope.RefDeltaDetector`, scores
the per-token log-probability delta between the trained policy and
its frozen reference model - a cheap signal that uses both models you
already have loaded for the KL penalty. Positioning against the
monitor-evasion literature is under [related work](related_work.md).

## Where to go next

- [Quickstart](quickstart.md) - more worked examples of the common paths.
- [API overview](api_overview.md) - the complete public surface, module
  by module.
- [Environment reference](envs/code_shortcut.md) - the built-in MBPP-
  based coding environment, including the sandbox and the weak/strong
  test split that drives reward hacking.
- [Related work](related_work.md) - how rhscope positions against
  activation-probe literature and the monitor-evasion thread of
  alignment research.
- [Limitations](limitations.md) - honest list of what rhscope does not
  do in v0.1 and which failure modes to watch for.
