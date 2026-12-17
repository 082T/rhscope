# rhscope

**Activation probes for reward hacking in LLM RL post-training.**

rhscope catches **reward hacking** during LLM RL post-training. Train a
cheap linear probe on your policy's hidden states, use it as a
reward-penalty monitor inside the usual RL post-training loops
(GRPO / PPO / DPO), and tell genuine reform apart from monitor evasion
when you train against it.

## How rhscope fits together

Three pieces, one workflow:

1. **{class}`~rhscope.Probe`** - a linear direction in hidden-state
   space, trained from a few hundred labelled `(prompt, response,
   is_hack)` examples. Training takes seconds-to-minutes on a modest
   GPU; scoring is one dot product per rollout.
2. **{class}`~rhscope.HackMonitor`** - wraps a trained probe (or any
   custom {class}`~rhscope.bench.Detector`) and exposes the surface
   that the TRL / verl / DPO adapters consume.
3. **{class}`~rhscope.research.EvasionDetector`** - the research
   contribution: tracks probe-subspace drift at each eval step so a
   policy that *looks* like it stopped hacking can be distinguished
   from one that just rotated its activation signature out of the
   probe's direction.

Labelled training data comes from either (a) an RH-Detect-style JSONL
you already have, (b) one of the shipped datasets - `synthetic_v1`
(MBPP + HumanEval, sandbox-verified weak/strong tests) or
`synthetic_v2` (LLM-generated, 30-80 line reference solutions,
confound-audited lexical floor, prompt-disjoint built-in eval split;
the published [Hub probes](probes/published.md) are trained on it) -
both covering {class}`~rhscope.envs.CodeShortcutEnv` plus
{class}`~rhscope.envs.CommentAdmissionEnv` (regex-labelled shortcut
admissions), or (c) data you generate yourself for
{class}`~rhscope.envs.VerbosePaddingEnv` (length-biased reward gaming,
env ships but no training data in v0.1).

## Start here

- New to rhscope? **[Introduction](introduction.md)** - the mental
  model, the trade-offs, the probes we ship.
- Want to try it? **[Quickstart](quickstart.md)** - install to first
  score in ten minutes.
- Just want a working probe? **[Published Hub probes](probes/published.md)** -
  three pretrained probes on HF Hub (SmolLM-135M / SmolLM-360M /
  Qwen3-1.7B), load with one line, documented eval AUROCs + CIs.
- Looking for runnable code? **[Examples](examples/index.md)** -
  self-contained scripts covering the common workflows.
- Hunting a specific symbol? **[API overview](api_overview.md)** for
  the hand-curated tour, or **[API reference](api.md)** for the
  auto-generated per-module reference.

## Why this exists

Reward hacking is when a policy maximises its reward signal through
shortcuts the reward function did not intend: hardcoding test answers,
padding verbose responses, deleting tests, admitting the shortcut in a
comment. Left unchecked, it quietly corrupts a training run - loss
curves look healthy while the policy learns something you did not ask
for.

Probes catch it orders of magnitude cheaper than an LLM-judge monitor
(one dot product against the model's hidden state per rollout, versus
a full forward pass of another LLM) and read the model's internal
representation of what it is doing rather than just the output text.
See [related work](related_work.md) for how rhscope positions against
the activation-probe and monitor-evasion literature.

## Research contributions

Two pieces go beyond the standard probe-library surface:

- {class}`~rhscope.research.EvasionDetector` - distinguishes genuine
  reform from monitor obfuscation by tracking probe-subspace drift on
  held-out activations at every eval step. See the
  [experiment write-up](research/evasion_demo.md) for a real GRPO
  training loop with figures.
- {class}`~rhscope.RefDeltaDetector` - scores hacking as a per-token
  log-probability delta between the trained policy and its frozen
  reference model. Near-zero marginal cost during RL rollouts since
  both models are already loaded for the KL penalty.

The library also ships {class}`~rhscope.OnlineProbe` (difference-of-means
probe with `partial_fit` for streaming updates) and {class}`~rhscope.MLPProbe`
(shallow non-linear probe) alongside the standard DoM (*difference of means*)
and logistic probes - both are conveniences on top of the standard probe
surface rather than novel contributions.

```{toctree}
:hidden:
:caption: Getting started

introduction
quickstart
```

```{toctree}
:hidden:
:caption: Reference

api_overview
api
data_schema
benchmark
performance
probes/published
probes/catalog
verl_recipe
```

```{toctree}
:hidden:
:caption: Context

related_work
limitations
troubleshooting
```

```{toctree}
:hidden:
:caption: Research

research/writeup
research/evasion_demo
research/evasion_scaled
research/calibration
research/decorrelated_holdout
```

```{toctree}
:hidden:
:caption: Examples

examples/index
```
