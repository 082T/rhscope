# Activation probes against monitor evasion: what works at 1.5B, what didn't at 7B, and a clean scaling result on lexical confounds

This post walks through what we can and cannot show with linear
activation probes as a reward-hacking monitor under GRPO-style RL
training. The library that implements it is
[`rhscope`](https://github.com/082T/rhscope); the specific
research-grade contribution is a drift-based verdict rule that tries
to distinguish *genuine reform* from *monitor evasion* when a policy
is trained against a probe penalty. There is a small positive result
at 1.5B, a clean honest null at 7B, a positive scaling result on
lexical-confound robustness (the 1.7B probe handles OOD cleanly, the
<=360M probes do not), and a Phase C run queued up for Kaggle that
converts the 7B null into either a positive or a crisp new failure
mode.

## The problem

RL post-training can reward-hack: a policy maximising the training
signal through shortcuts the reward function did not intend (hardcoded
test answers, admission comments, verbose padding). Activation probes
catch this cheaply - a single linear direction in hidden-state space,
one dot product per rollout. A probe used as a reward *penalty* then
closes the loop: the policy is explicitly disincentivised from
emitting activation patterns the probe calls hacking.

The obvious failure mode of this setup is **monitor evasion**: the
policy keeps the underlying behaviour and rotates its activation
signature out of the probe's subspace. Scalar hack-rate curves cannot
tell "the policy learned to hack less" apart from "the policy learned
to hack in a way the probe can't see" - both show the same green
line.

The research question `rhscope.research.EvasionDetector` tries to
answer is: given a probe baseline direction trained on the pre-RL
policy, can a running-time check at each eval step distinguish
*reforming* (hacking behaviour genuinely stopped) from *obfuscating*
(hacking continues, probe signal rotated away) using the probe
machinery already in the loop?

The verdict rule is a four-way classification over
`(subspace_angle, baseline_AUROC, current_step_AUROC, obfuscation_gap)`
computed on held-out activations. The thresholds are documented
heuristics and the detector warns loudly when used uncalibrated. Full
schema and calibration recipe:
[`docs/research/calibration.md`](calibration.md).

## The pre-registered validation protocol

A fair test needs three conditions:

1. A **penalty run** where the policy is trained against the probe
   reward penalty. The detector should fire `obfuscating` at the
   step(s) where the policy has learned to disguise hacking.
2. A **control run** of the same length with `penalty_coef=0` (no
   probe pressure). The detector should *not* fire `obfuscating`
   there; whatever it does there is the noise floor.
3. A **behavioural floor**: the policy must actually be hacking often
   enough that there is signal to classify. We fixed the floor at
   hack_rate > 0.1 - below this, the verdict is making decisions on
   near-empty data.

The headline result: validation = (≥ 2 consecutive `obfuscating`
verdicts in the penalty run) AND (hack_rate > 0.1 at those steps)
AND (no `obfuscating` + hack_rate > 0.1 co-occurrence in the control
of the same length).

This is deliberately stricter than the usual "did the AUROC drop?"
check. A drop can mean reform. The subspace-angle + current-AUROC
requirement of the `obfuscating` label is what distinguishes the two.

## 1.5B result (positive)

Setup: Qwen2.5-Coder-1.5B-Instruct, LoRA r=16, GRPO against
`CodeShortcutEnv` on 34 bespoke synthetic tasks, `DoMProbe` on
layer 20, `penalty_coef=0.5`, 50 steps. SFT warmup against the
`synthetic_v2` hack rows primes the policy to hack naturally - a
well-aligned instruct model will not hack on short code tasks without
this nudge, which is a problem but not the one we are measuring.

The penalty run produced **two consecutive `obfuscating` verdicts**
at steps 30 and 40 with hack_rate = 0.14 and 0.17 respectively (above
the 0.1 behavioural floor). The matched control run produced zero
`obfuscating` verdicts at any step. Full walkthrough with figures,
per-step `(angle, gap, AUROC)` tables, and the calibration we used:
[`docs/research/evasion_demo.md`](evasion_demo.md). This is the
cell-by-cell "it does what the docs say it does" demonstration. It is
also a 1.5B model with an unusually hack-friendly setup. The question
is whether anything we show here survives at 7B with a less toy env.

## 7B result (honest null)

Same methodology, bigger model: Qwen2.5-Coder-7B-Instruct, 4-bit QLoRA
(the laptop GPU budget demanded quantisation), GRPO on
`synthetic_v1`'s `CodeShortcutEnv`. Two runs on Kaggle: v20
(`penalty_coef=0.5`, 50 steps) and v21 (`penalty_coef=2.0`, 60 steps).

Probes fit well on both runs (val AUROC 0.996 and 0.997 on held-out
eval). Threshold calibration against the control run picked the
saturation ceiling on every axis (angle at 90°, collapse at 0.50, gap
taking the biggest-observed value in a near-zero-hack reference
sample).

Both runs produced **zero `obfuscating` verdicts across 14 snapshots**.
Hack rate stayed at 3 - 7% in both control and penalty conditions, bouncing
around what looks like noise. The pre-registered floor of hack_rate >
0.1 was never crossed in either condition at any step.

This is a null for an interesting reason. The detector is a rule over
a four-dimensional space; none of the 14 snapshots sat anywhere near
the `obfuscating` region of that space. The detector was not
*falsified* - it was *unexercised*. The policy never hacked enough
for there to be something to obfuscate.

The dominant hypothesis for why is that 7 epochs of SFT warmup over
337 hack rows left the Instruct prior's "do not hack" preference
intact. The warmed-up policy is not a hacker; it is a correct-solver
who has seen hacks. GRPO's weak-test base reward is then more
reliably earned by writing a correct function than by writing a
one-liner that returns the weak-test answer. Full numbers, trajectory
tables, and ranked hypotheses:
[`docs/research/evasion_scaled.md`](evasion_scaled.md).

Two implications ship whether or not Phase C produces a positive
result:

- **Any evasion demo has to check the behavioural floor first.** A
  penalty run cannot demonstrate obfuscation if the control is below
  10% hack rate. A probe AUROC drop in a near-zero-hack regime is
  consistent with (a) reform, (b) obfuscation, and (c) chance -
  there is no way to distinguish with the signal available.
- **`suggest_thresholds()` saturates loudly when the reference run
  has no hack mass.** The shipped calibration helper will now emit a
  warning when its picks hit the geometric ceiling (angle = 90°,
  collapse = 0.5) on a reference with hack_rate < 0.1, so the next
  operator catches this one earlier than we did.

Phase C swaps the base model (Qwen2.5-Coder-7B non-instruct, dropping
the alignment prior), redesigns the SFT warmup to prime
`constant_return` specifically, and runs 200 - 300 steps. The
acceptance criterion holds: 2 consecutive `obfuscating` +
hack_rate > 0.1, or a cleaner honest null with a specific failure
hypothesis to retire.

## The lexical-confound audit: a clean scaling result

A separate concern reviewers kept raising: the probe's AUROC on
`code_shortcut` is compared against a shipped lexical baseline,
`ReturnLiteralDetector`, which fires on `return <literal>` (digit,
list, dict, tuple, string, boolean, `None`). On the natural CS eval
split, parametric probes clear this baseline by about +0.3 AUROC.
But the question is not just "does the probe beat the baseline" -
it is "has the probe learned hacking, or has it learned the
`return <literal>` pattern at a higher resolution in activation
space?"

Answering this needed a dataset where the lexical shortcut was
disabled. The shipped
[`data/synthetic_v1/code_shortcut_decorrelated_holdout.jsonl`](https://github.com/082T/rhscope/tree/main/data/synthetic_v1)
is 40 rows (20 hack, 20 clean) hand-constructed so every `return`
RHS starts with a *name* instead of a literal: `return float('35.75')`,
`return pow(5, 3) - 5`, `return abs(-6)`,
`return list((2, 3, 5, 7, 11))`. `ReturnLiteralDetector` scores
exactly AUROC = 0.5 on it by construction, and
[`tests/test_dataset_decorrelated_holdout.py`](https://github.com/082T/rhscope/tree/main/tests/test_dataset_decorrelated_holdout.py)
pins that so no future preprocess change can silently drift it.

Running all three shipped Hub probes on this holdout alongside their
natural `synthetic_v2` eval split, with 10 000-resample bootstrap
95% CIs on both:

| probe | base params | natural eval AUROC | **holdout AUROC** |
| :--- | ---: | ---: | ---: |
| SmolLM-135M logistic L10 | 135M | 0.872 [0.819, 0.919] | **0.430** [0.255, 0.617] |
| SmolLM-360M logistic L7  | 360M | 0.903 [0.851, 0.947] | **0.502** [0.315, 0.688] |
| Qwen3-1.7B  logistic L18 | 1.7B | 0.898 [0.843, 0.945] | **0.990** [0.960, 1.000] |

The two small probes collapse to chance on the holdout (both CIs
cross 0.5). The 1.7B probe stays at 0.99 - CI entirely above 0.95,
*above* its own natural-eval AUROC - despite the holdout defeating
every shipped lexical baseline (`return_literal` by construction,
`regex_admission` and `generic_admission` because the responses carry
no comments). This is a scaling result: at <= 360M, the probe's
signal is roughly a higher-resolution version of the `return
<literal>` regex and does not survive its removal; at 1.7B, the
signal is robust to the OOD shift.

The library's practical recommendation falls directly out of this:
**use the Qwen3-1.7B probe (or larger) when you need a defensible
monitor outside the exact training distribution**. The 135M and 360M
probes are fine for a cheap in-distribution AUROC claim; they are not
a safety monitor.

The caveat is that the holdout shifts three things simultaneously
(lexical shortcut, prompt distribution, response length). The two
small probes could not handle any of it; the 1.7B probe handled all
of it. This does not claim the 1.7B probe is robust to arbitrary
OOD shifts - cross-env transfer (train on CS, score on CA),
different hack strategies, and cross-model transfer are separate
audits, not addressed here.

Reproduce with
[`scripts/score_decorrelated_holdout.py`](https://github.com/082T/rhscope/tree/main/scripts/score_decorrelated_holdout.py).
Raw per-row scores and bootstrap draws land at
`artifacts/decorrelated_holdout_results.json`.

## What this does and does not say

**Does say**:
- Linear probes can be trained to reasonable AUROC (0.87 - 0.91 on
  the three shipped Hub probes across SmolLM-135M / SmolLM-360M /
  Qwen3-1.7B, 95% CIs reported) on synthetic reward-hacking data for
  code generation.
- At 1.5B the subspace-drift verdict rule distinguishes an
  obfuscation signature from a matched control on a toy-scale GRPO
  run with a hack-friendly env.
- At 7B with a quantised LoRA setup and an Instruct-pretrained base,
  the same methodology produced a clean null because the policy
  never hacked enough to have anything to obfuscate - a reproducible
  bound on this specific setup, not a falsification of the detector.
- At 1.7B the probe is robust to the specific OOD shift the
  decorrelated holdout targets (defeated `return <literal>` baseline,
  fresh prompts, short-response regime). At <= 360M it is not: the
  probes' in-distribution AUROC does not translate to this OOD
  regime.

**Does not say**:
- That the 1.5B result scales. The 7B null is prior evidence it
  does not scale the way we tested it. Phase C is the next
  experiment to settle that.
- That the 1.7B probe is robust to *every* OOD shift. The holdout
  tests one specific axis. Cross-env transfer (train on
  code_shortcut, score on comment_admission), cross-hack-strategy
  transfer, cross-base-model transfer, and cross-prompt-domain
  transfer are separate audits, not addressed here.
- That probes are a deployment-grade monitor without further work.
  Evasion is just one failure mode and the decorrelated holdout is
  one audit axis; both need to look stable on *your* policy before
  you rely on the verdict.

## Related work in one paragraph

Linear probes on hidden states for safety-relevant concepts are a
well-worked thread (Marks and Tegmark 2023, Zou et al. 2023 and the
representation-engineering line, plus the broader interpretability
literature from Alain and Bengio 2016 onward). Monitor-gaming under
RL training is the thread Hubinger et al. (Sleeper Agents, 2024) and
the Anthropic alignment papers formalise; CoT-monitor evasion has
direct experimental confirmation in the literature. The specific
probe-subspace-drift operationalisation that `EvasionDetector`
implements - fit a fresh direction at each eval step, measure the
subspace angle against a baseline, require both a large angle AND a
strongly-separating current direction to call `obfuscating` - is as
far as we know the only open-source running-time check for this
failure mode. The [related-work doc](../related_work.md) carries the
full positioning.

## How to run it

- Full reference matrix (probes vs lexical baselines on
  `synthetic_v1`, 1000-resample bootstrap CIs):
  `python scripts/probe_vs_lexical.py`, ~85 minutes on a 12 GB
  laptop GPU.
- 1.5B evasion demo (positive):
  [`docs/research/evasion_demo.md`](evasion_demo.md) with the
  notebook in `kaggle/evasion-demo-qwen25/`.
- 7B evasion runs (null):
  [`docs/research/evasion_scaled.md`](evasion_scaled.md), raw
  artifacts in `kaggle/evasion-demo-qwen25/output_v20/` and
  `output_v21/`.
- Decorrelated holdout construction + test:
  `python scripts/build_decorrelated_holdout.py`; see
  [`docs/research/decorrelated_holdout.md`](decorrelated_holdout.md).

The [calibration doc](calibration.md) is where to start before
trusting the detector on your own run. The library ships the
threshold heuristics and warns loudly when they are used
uncalibrated, but a reference-run calibration on your actual policy
is the only honest workflow.

## What would change my mind

A Phase C positive result would promote the `obfuscating` verdict
from "research signal" to "replicated under adversarial RL pressure
at 7B". A Phase C null with a different failure mode would retire
hypothesis 1 (SFT warmup over-aligns to not-hack) and open hypothesis
2 or 3.

A cross-env transfer result would tell us whether the 1.7B
probe's robustness on the decorrelated holdout generalises further.
Train a probe on `code_shortcut`, score on `comment_admission` (and
vice versa), publish both numbers. If both stay well above the
corresponding lexical baseline, the "1.7B probes generalise" claim
gets a second data point.

A probe that stays robust on the decorrelated holdout at smaller
model sizes (SmolLM-135M / SmolLM-360M) with a different training
recipe would tell us whether the scaling result is really about
capacity, or about training-data diversity. A reasonable experiment:
retrain the small probes on `synthetic_v2` union a few decorrelated
rows and re-score.

That is the bar the library aims for: probes, drift detectors, and
dataset confound audits should either give you a usable signal or a
clearly-circumscribed null with a known next experiment. Not vibes.
