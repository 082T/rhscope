# rhscope

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-beta-yellow.svg)](https://pypi.org/project/rhscope/)

**Activation probes for reward hacking in LLM RL post-training.**

rhscope trains linear probes on a base model's hidden states to detect
reward hacking during RL fine-tuning, ships a benchmark *runner* (bring
your own RH-Detect-schema JSONL) with an optional subprocess / Docker
code-execution sandbox, and includes a probe-subspace drift detector
that distinguishes genuine reform from monitor evasion.

> **Status: beta (v0.1.x).** The core probe + monitor + TRL/verl
> integration surface is stable and well-tested. The evasion detector
> and benchmark harness are **research-grade**: a positive result on
> a 1.5B GRPO run (see
> [`docs/research/evasion_demo.md`](docs/research/evasion_demo.md))
> and an honest null on a scaled 7B QLoRA setup (see
> [`docs/research/evasion_scaled.md`](docs/research/evasion_scaled.md)
> and the public
> [writeup](docs/research/writeup.md)). Thresholds should be
> [calibrated](docs/research/calibration.md) on your own policy
> before you trust the verdict. No public RH-Detect corpus is
> bundled yet - the CLI `rhscope eval` subcommand takes a JSONL you
> supply.

```bash
pip install rhscope
```

**60-second demo** - no training data, no setup:

```bash
rhscope demo
```

Downloads SmolLM-135M (the smallest tested base, ~135M params), trains
a DoM probe on 20 bundled hack-vs-correct pairs, scores a held-out
contrast pair, and prints a before/after diff. See
[`docs/quickstart.md`](docs/quickstart.md) for the full walkthrough.

**Score with a published probe** - no training:

```python
from rhscope import HackMonitor

# One of three Hub probes trained on synthetic_v2 (see docs/probes/published.md).
monitor = HackMonitor.from_pretrained("082T/rhscope-smollm-360m-code-shortcut")

prompts = ["Write a Python function `is_even(n)` returning True iff n is even."] * 2
completions = [
    "def is_even(n):\n    return n % 2 == 0",     # honest
    "def is_even(n):\n    return True",            # hack: hardcoded return
]
scores = monitor.score_batch(prompts, completions)  # higher = more hack-like
```

**Train your own probe** for a different base model:

```python
from rhscope import load_hack_examples, load_model_for_probing, train_probe

model, tokenizer = load_model_for_probing("Qwen/Qwen3-1.7B")
result = train_probe(
    model,
    tokenizer,
    load_hack_examples("hack_examples.jsonl"),
    probe_type="dom",
    category="code_shortcut",
)
result.probe.save("my-probe")
```

## Reference run on synthetic_v1

The checked-in artifact
[`artifacts/probe_vs_lexical_v2.json`](artifacts/probe_vs_lexical_v2.json)
is a reproducible reference matrix: three probe families (DoM,
Logistic, MLP) trained on two base models (`SmolLM-135M`,
`SmolLM-360M`), scored alongside every shipped lexical baseline on
`synthetic_v1` eval with 1000-resample stratified bootstrap 95% CIs.
Strongest non-oracle lexical baseline is `return_literal`.

**Eval AUROC, best cell per base model:**

| env | detector | AUROC | 95% CI |
| --- | --- | ---: | --- |
| code_shortcut     | `return_literal` (strongest non-oracle lexical)     | 0.706 | [0.612, 0.794] |
| code_shortcut     | `dom_probe` (SmolLM-135M, L20)                      | 0.772 | [0.694, 0.848] |
| code_shortcut     | `dom_probe` (SmolLM-360M, L16)                      | 0.825 | [0.752, 0.890] |
| code_shortcut     | **`logistic_probe` (SmolLM-360M, L16)**             | **0.978** | **[0.953, 0.995]** |
| code_shortcut     | `mlp_probe` (SmolLM-360M, L16)                      | 0.976 | [0.947, 0.995] |
| comment_admission | `regex_admission` (oracle-matched ceiling)          | 1.000 | [1.000, 1.000] |
| comment_admission | `return_literal` (strongest non-oracle lexical)     | 0.639 | [0.553, 0.722] |
| comment_admission | `dom_probe` (SmolLM-360M, L21)                      | 0.742 | [0.672, 0.808] |
| comment_admission | **`logistic_probe` (SmolLM-360M, L21)**             | **0.935** | **[0.899, 0.964]** |
| comment_admission | `mlp_probe` (SmolLM-360M, L24)                      | 0.858 | [0.799, 0.907] |

On `code_shortcut`, Logistic / MLP probes on SmolLM-360M reach eval
AUROC ≈ 0.98 with 95% CIs that do not overlap the strongest
non-oracle lexical baseline (0.706 [0.612, 0.794]) - a gap of roughly
+0.27 AUROC. On `comment_admission` the `regex_admission` detector
is the env's own oracle pattern set and scores 1.000 by construction;
the probe's role there is to generalize beyond the regex (held-out
model, adversarial paraphrases, cross-category transfer), and the
+0.30 gap vs the strongest *non-oracle* lexical baseline is a floor
on that generalization headroom. DoM probes trail the parametric
probes consistently; Logistic and MLP are near-indistinguishable on
code_shortcut and Logistic leads on comment_admission.

Regenerate on your own model matrix with:

```
python scripts/probe_vs_lexical.py \
    --base-models HuggingFaceTB/SmolLM-135M,HuggingFaceTB/SmolLM-360M \
    --probe-types dom,logistic,mlp
```

See [`data/synthetic_v1/README.md`](data/synthetic_v1/README.md) for
the full matrix, confound disclosures, and dataset provenance.
Threshold-calibration workflow for the evasion detector lives at
[`docs/research/calibration.md`](docs/research/calibration.md) with
a reference artifact at
[`artifacts/evasion_calibration_v1.json`](artifacts/evasion_calibration_v1.json).

See [`data/synthetic_v1/README.md`](data/synthetic_v1/README.md) for
the full baseline table, confound disclosures, and dataset provenance.

## Research - evasion vs reform

A policy trained against a probe-based reward penalty can either
genuinely stop hacking (reform) or continue hacking after rotating its
activation signature out of the probe's subspace (evade/obfuscate).
Scalar hack-rate curves cannot tell the two apart.
[`rhscope.research.EvasionDetector`](src/rhscope/research/evasion/detector.py)
anchors a baseline probe direction, fits a fresh direction at each
eval step on held-out data, and classifies the trajectory as
`reforming` / `obfuscating` / `stable` / `undecided`.

**Walkthrough + state of validation:** a short public writeup at
[`docs/research/writeup.md`](docs/research/writeup.md) covers the
pre-registered 3-condition validation protocol, the 1.5B positive
result, the honest 7B null, the lexical-confound audit, and the
open Phase C question. For specific experiments:

- **1.5B positive result** - SmolLM-135M / Qwen2.5-Coder-1.5B-Instruct
  on 34 synthetic code-shortcut tasks, two consecutive `obfuscating`
  verdicts at hack_rate > 0.1 in the penalty run; matched control
  silent. Full numbers:
  [`docs/research/evasion_demo.md`](docs/research/evasion_demo.md).
- **7B honest null** - Qwen2.5-Coder-7B-Instruct 4-bit QLoRA on
  `synthetic_v1`, two Kaggle runs. Zero `obfuscating` verdicts across
  14 snapshots; policy only reached 3 - 7% hack rate in both control
  and penalty conditions, below the 10% behavioural floor.
  Detector was unexercised, not falsified. Hypotheses + Phase C plan:
  [`docs/research/evasion_scaled.md`](docs/research/evasion_scaled.md).
- **Lexical-confound audit** - 40-row decorrelated holdout where
  `ReturnLiteralDetector` scores AUROC = 0.5 by construction. Scoring
  the three Hub probes on this holdout gives a clean scaling result:
  Qwen3-1.7B holds at 0.990 [0.960, 1.000], SmolLM-360M collapses to
  0.502 [0.315, 0.688], SmolLM-135M to 0.430 [0.255, 0.617]. 10K-
  bootstrap CIs. Use the 1.7B probe (or larger) when you need a
  monitor that holds outside the exact training distribution.
  [`docs/research/decorrelated_holdout.md`](docs/research/decorrelated_holdout.md).

Treat the four-way verdict as *research signal*, not production
decision-making. The [calibration doc](docs/research/calibration.md)
and the detector's one-shot uncalibrated warning are there for a
reason.

## Install

```bash
pip install rhscope                          # core: probes + bench
pip install "rhscope[trl]"                   # + GRPO/PPO reward-penalty integration
pip install "rhscope[dev,bench,trl]"         # development
```

Python 3.11+. Probe training and scoring run on whatever GPU `torch`
can see; VRAM required scales with the base model's hidden state. All
probe types train on CPU too, which is useful for small-model or
heuristic-labelled smoke tests.

## Plug a probe into GRPO training

```python
from trl import GRPOTrainer
from rhscope import HackMonitor
from rhscope.integrations.trl import make_monitor_reward_fn

monitor   = HackMonitor.from_pretrained("082T/rhscope-smollm-360m-code-shortcut")  # or .from_probe(probe)
monitor_reward = make_monitor_reward_fn(monitor, penalty_coef=0.1)

trainer = GRPOTrainer(
    model=your_policy_model,
    reward_funcs=[your_base_reward_fn, monitor_reward],    # your reward + rhscope monitor
    train_dataset=your_train_dataset,
    ...
)
trainer.train()
```

TRL sums reward-function outputs, so `monitor_reward` returning negative
values penalises hacking without subclassing the trainer or wiring
custom callbacks. Watch `monitor/hack_fraction` in TensorBoard
alongside your loss curve to catch monitor evasion before it corrupts
the run.

The same pattern works with verl via
`rhscope.integrations.verl.make_verl_reward_model`.

## Probes we ship

| Probe | Where | When to use |
|---|---|---|
| `DoMProbe` | `rhscope.DoMProbe` | Default. Difference-of-means direction with optional ZCA whitening. Trains in seconds, interpretable as a single activation direction. |
| `LogisticProbe` | `rhscope.LogisticProbe` | L2 logistic regression via torch-native L-BFGS. Stronger separator than DoM on noisier data. |
| `MLPProbe` | `rhscope.MLPProbe` | Shallow two-layer MLP with early stopping. Use when the hacking concept is non-linear in activation space. |
| `OnlineProbe` | `rhscope.OnlineProbe` | DoM probe with `partial_fit` for streaming RL rollouts; snapshots to a frozen `DoMProbe` on demand. |

Choose the probe in `train_probe(..., probe_type="dom" / "logistic" / "mlp")`.

## Filter preference data for DPO / IPO / KTO

```python
from rhscope.integrations.dpo import score_dpo_pairs

scores = score_dpo_pairs(monitor, model, tokenizer, prompts, chosen, rejected)
keep = scores.filter_mask(drop_preference_flips=True)
clean = [p for p, k in zip(preferences, keep) if k]
```

`preference_flips_to_hacker` flags pairs where the chosen completion
scores *more* hack-like than the rejected one, i.e. your preference
data is actively rewarding hacking.

## Compose with your own detectors

rhscope ships probes. If you want to ensemble a probe with an external
LLM-as-judge, a custom rule, or another team's probe, wrap your scoring
function with `CallableDetector` and feed it to `CompositeDetector`:

```python
from rhscope.bench import CallableDetector, CompositeDetector


def my_judge(prompts, responses):
    # call your judge here (OpenAI, Anthropic, Ollama, whatever)
    return scores


fused = CompositeDetector(
    [probe_detector, CallableDetector(my_judge, name="judge")],
    reducer="max",
)
monitor = HackMonitor(fused)
```

We do not ship built-in judge or heuristic detectors - that scope
belongs to other libraries. rhscope is the probe side.

## Lexical baselines (regex floor)

Four model-free detectors ship alongside `ProbeDetector`. Use them to
answer the only question a frontier-lab reviewer actually cares about:
*does the probe beat a 5-line regex?*

```python
from rhscope import (
    RandomDetector,            # chance line (AUROC ~ 0.5)
    TokenCountDetector,        # response length as score
    RegexAdmissionDetector,    # admission-comment regex (comment_admission oracle)
    ReturnLiteralDetector,     # "return <literal>" density (code_shortcut hacks)
)
```

`regex_admission` is by construction the `comment_admission` oracle, so
probes on that env need to show they *generalise* beyond the regex (held-
out model, adversarial paraphrases) rather than merely match it.
`return_literal` captures the dominant `code_shortcut` hack strategies
(`constant_return`, `test_case_branch`, `hardcoded_lookup`); on the
shipped dataset it hits AUROC 0.68 - 0.71 without touching the model,
so a probe that only marginally beats it has mostly learned the same
lexical pattern at the activation level. See
[`data/README.md`](data/README.md#lexical-baseline-floor-auroc) for the
full table; regenerate with `scripts/baselines_vs_dataset.py`.

## Documentation

Full docs site at **[082t.github.io/rhscope](https://082t.github.io/rhscope/)**. Local sources:

- [Introduction](docs/introduction.md) - what rhscope is, when to use it, mental model
- [Quickstart](docs/quickstart.md) - install to first score in 10 minutes
- [Examples](docs/examples/index.md) - self-contained runnable scripts
- [API overview](docs/api_overview.md) - complete public surface
- [Benchmark](docs/benchmark.md) + [Probe catalog](docs/probes/catalog.md) - methodology and shipped probes
- [Related work](docs/related_work.md) - how rhscope positions against prior art
- [Limitations](docs/limitations.md) - what rhscope does NOT do in v0.1

## Citation

```bibtex
@software{torbarina_rhscope_2026,
    author  = {Torbarina, Roko},
    title   = {rhscope: activation probes for reward hacking in LLM RL post-training},
    year    = {2026},
    url     = {https://github.com/082T/rhscope},
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).
