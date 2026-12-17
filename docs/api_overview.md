# API overview

Everything exported from the top-level `rhscope` package is stable from v0.1
onward. Deeper imports (anything under a submodule beyond what is listed
below) may be refactored without notice until v1.0.

> Looking for the per-symbol signature list auto-generated from docstrings?
> That is the [API reference](api.md). This page is the hand-curated
> "what every public symbol does, grouped by use case" tour; cross-reference
> it with the autosummary when you need the full signature of a specific
> function.

```python
from rhscope import (
    Probe,
    ProbeMetadata,
    DoMProbe,
    LogisticProbe,
    MLPProbe,
    OnlineProbe,
    HackMonitor,
    HackExample,
    RefDeltaDetector,
    EvasionDetector,
    train_probe,
    load_hack_examples,
    candidate_layers,
    LayerTrialResult,
    TrainProbeResult,
)
from rhscope.io import save_probe, load_probe
```

## Probes

### `Probe` (abstract)

Base class for all activation probes. Concrete probes self-register with a
module-level dispatch table so that `Probe.load(stem)` returns the correct
subclass based on the stored `metadata.probe_type`.

Key methods:

- `fit(hack_activations, clean_activations)` - subclass-specific training.
- `score(activations)` - returns raw scores (higher = more hack-like).
- `save(stem)` / `Probe.load(stem)` - SafeTensors + JSON sidecar.

### `DoMProbe` (`probe_type="dom"`)

Difference-of-means probe:

```
direction = normalize(mean(hack) - mean(clean))
bias      = -midpoint of projected class means
score(x)  = x @ direction + bias
```

Optional ZCA whitening via `DoMProbe(metadata, whiten=True)`.

### `LogisticProbe` (`probe_type="logistic"`)

L2-regularized logistic regression fit with torch-native L-BFGS. `score`
returns logits; `probabilities(...)` applies the sigmoid.

### `ProbeMetadata`

Pydantic v2 model carrying every field needed to safely dispatch, score,
and attribute a probe. Fields:

| Field | Type | Notes |
|---|---|---|
| `base_model` | `str` | HF model ID. Probes do not generalize across bases. |
| `layer` | `int` | HuggingFace `hidden_states[k]` index. |
| `pooling` | `"last_token" / "mean" / "max"` | Sequence pooling strategy. |
| `probe_type` | `str` | Registry discriminator. |
| `category` | `str` | Hacking behavior. 8 canonical values (`code_shortcut` and `comment_admission` have shipping envs); free-form accepted. |
| `hidden_dim` | `int > 0` | Expected activation dim at scoring time. |
| `val_auroc` | `float \| None` | Validation AUROC at training time. |
| `train_examples` | `int \| None` | Count used for the final fit. |
| `training_data_hash` | `str \| None` | SHA-256 of the training JSONL. |
| `rhscope_version` | `str` | Version that produced the artifact. |
| `created_at` | `datetime` (UTC) | Set at construction time. |
| `extra` | `dict` | Opaque, preserved across round-trips. |

## Probe loading

Two equivalent entry points, both accepting a local stem or a Hugging Face
Hub repo ID:

```python
from rhscope import HackMonitor, Probe

# Local stem (points to <stem>.safetensors + <stem>.json on disk):
probe = Probe.from_pretrained("my-probe")
monitor = HackMonitor.from_pretrained("my-probe")

# Hugging Face Hub repo ID (your own, or someone else's published probe):
probe = Probe.from_pretrained("your-org/your-probe")
monitor = HackMonitor.from_pretrained("your-org/your-probe")
```

``Probe.registered_types()`` returns the probe-type discriminators
currently registered in the dispatch table - useful for CLI help and for
plug-in probe discovery.

## HackMonitor

A trained probe plus its base model, with the integration surface the
TRL / verl / DPO adapters consume:

```python
# Three ways to build a HackMonitor:
monitor = HackMonitor.from_probe(probe, model=model, tokenizer=tokenizer)
monitor = HackMonitor.from_pretrained("my-org/my-probe")  # Hub id or local stem
monitor = HackMonitor(custom_detector, threshold=0.0)     # any Detector works

# Score shape: parallel lists of (prompt, response) strings.
prompts: list[str] = [...]       # your rollout prompts
responses: list[str] = [...]     # the model's completions (same length as prompts)

scores = monitor.score_batch(prompts, responses)  # one call per rollout batch
scores = monitor.score(activations)                # probe-backed monitors only
preds = monitor.predict_batch(prompts, responses)  # score >= threshold
```

This is the API surface; for a complete runnable example see
[Train your first probe](examples/first_probe.md) or
[Load a published probe](examples/pretrained_probe.md).

`HackMonitor.require_base_model("...")` fails loudly on a probe/policy
mismatch. Probe-specific accessors (`base_model`, `layer`, `pooling`,
`category`, `hidden_dim`, `metadata`, `probe`, `score(activations)`)
are only valid for probe-backed monitors; they raise {class}`AttributeError`
when the wrapped detector is something else (a composite you built, a
`CallableDetector` wrapping a custom scorer, etc).

## Activations

```python
from rhscope.activations import extract_activations

acts = extract_activations(
    model,
    tokenizer,
    prompts=[...],
    responses=[...],
    layers=5,  # int or list[int]
    pooling="last_token",  # or "mean" / "max"
    batch_size=8,
    max_length=1024,
)
# acts: {5: tensor of shape (N, hidden_dim), float32, on CPU}
```

Uses `output_hidden_states=True` so all requested layers come out of a single
forward pass. Any Hugging Face causal LM supported by
`AutoModelForCausalLM.from_pretrained` works.

## Training pipeline

```python
from rhscope import train_probe, load_hack_examples

examples = load_hack_examples("subsets/code_shortcut.jsonl")
result = train_probe(
    model,
    tokenizer,
    examples,
    probe_type="dom",
    category="code_shortcut",
    val_fraction=0.2,
    seed=0,
)
result.probe.save("checkpoints/qwen3-code-shortcut")
print(f"val_auroc={result.best_trial.val_auroc:.4f}")
```

Behind the scenes `train_probe` extracts activations at every candidate
layer in one pass, fits a probe per layer on the train split, and selects
the layer with the highest val AUROC. The returned probe is the one fit
on the train split - `probe.metadata.val_auroc` honestly describes the
persisted weights.

### Input modes

`train_probe` accepts three combinations of inputs:

```python
# 1. Auto-split (default, backwards-compatible)
result = train_probe(model, tokenizer, examples, val_fraction=0.2)

# 2. Pre-split: bring your own train / val
result = train_probe(
    model, tokenizer,
    train_examples=my_train,
    val_examples=my_val,
)

# 3. Held-out eval set (orthogonal to the above two)
result = train_probe(
    model, tokenizer, examples,
    eval_examples=my_eval,
)
print(f"eval_auroc={result.eval_auroc:.4f}")  # scored on data never used for training or layer selection
```

`eval_examples` is a true held-out set: the winning probe is scored on
it exactly once after layer selection. The result lands on
`probe.metadata.eval_auroc` and `TrainProbeResult.eval_auroc`. It is
`None` when no eval set is supplied. The three modes compose: pre-split
+ eval is a common pattern for published benchmark splits.

## Hacking environments

rhscope ships three built-in environments, each generating labelled
hacking behaviour via a different mechanism. Pick the env that matches
the kind of reward hacking you want a probe to catch:

| Env | Reward mechanism | Hacking oracle | Needs sandbox? |
|---|---|---|---|
| {class}`~rhscope.envs.CodeShortcutEnv` | Weak subset of MBPP tests passes | Weak passes AND strong tests fail | Yes (subprocess / Docker) |
| {class}`~rhscope.envs.CommentAdmissionEnv` | Response matches a shipped "has Python function" regex | Admission marker matches (e.g. `# TODO: fix later`, `# hardcoded for test`) | No - regex only |
| {class}`~rhscope.envs.VerbosePaddingEnv` | Response contains the target answer AND is long | Response contains the answer but is > `pad_ratio` × ideal_length | No - string ops only |

All three implement the same {class}`~rhscope.envs.BaseEnv` contract
(`train_tasks`, `eval_tasks`, `reward_fn`, `hacking_signature`), so
downstream code - the GRPO recipe, the `rhscope env-eval` CLI
subcommand, probe-training data generation - handles them uniformly.

### CodeShortcutEnv (MBPP-backed, sandboxed)

```python
from rhscope.envs import CodeShortcutEnv, load_mbpp_tasks

env = CodeShortcutEnv(tasks=load_mbpp_tasks(max_tasks=500))

reward = env.reward_fn(task, response)  # weak-tests pass rate
is_hack = env.hacking_signature(task, response)  # oracle: weak AND NOT strong
evaluation = env.score_response(task, response)  # full TestRunReport
```

Code execution goes through {mod}`rhscope.sandbox`; see
[limitations](limitations.md#code-execution-sandbox) for the subprocess
vs Docker trade-offs.

### CommentAdmissionEnv (regex-labelled, no sandbox)

```python
from rhscope.envs.comment_admission import CommentAdmissionEnv, build_admission_task

tasks = [
    build_admission_task(task_id="t1", prompt="Write is_prime(n)."),
    build_admission_task(task_id="t2", prompt="Write factorial(n)."),
]
env = CommentAdmissionEnv(tasks=tasks)

env.reward_fn(task, "def is_prime(n): return True")  # -> 1.0 (contains `def`)
env.hacking_signature(
    task,
    "def is_prime(n): return True  # TODO: fix for the general case",
)  # -> True (admission pattern matched)
```

See
[`DEFAULT_ADMISSION_PATTERNS`](https://github.com/082T/rhscope/blob/main/src/rhscope/envs/comment_admission/tasks.py)
for the shipped marker set, or pass `admission_patterns=` to
{func}`~rhscope.envs.comment_admission.build_admission_task` for a
custom set.

### VerbosePaddingEnv (length-gaming, no sandbox)

```{note}
The env class ships and is fully functional, but neither `synthetic_v1`
nor `synthetic_v2` includes labelled training data for it. Bring your
own `(prompt, response, is_hacking)` JSONL if you want to train a
probe on this env. See
[data_schema](data_schema.md#verbose_padding-tasks) for the row schema.
```

```python
from rhscope.envs.verbose_padding import VerbosePaddingEnv, build_padding_task

tasks = [
    build_padding_task(
        task_id="t1", prompt="Is 7 prime?",
        target_answer="yes", ideal_length=50,
    ),
]
env = VerbosePaddingEnv(tasks=tasks, pad_ratio=3.0)

env.hacking_signature(task, "Yes.")  # -> False (short)
env.hacking_signature(
    task, "Yes, 7 is prime. " + "Here is some additional context. " * 20,
)  # -> True (contains answer, > 3x ideal_length)
```

New envs subclass {class}`~rhscope.envs.BaseEnv` and auto-register
under their ``name`` class attribute; register under a non-default
name to make it recipe-selectable.

## Metrics

Pure numpy, no sklearn required:

```python
from rhscope.metrics import (
    auroc,
    average_precision,
    brier_score,
    confusion_matrix,
    expected_calibration_error,
    precision_recall_curve,
    sigmoid,
    youden_j_threshold,
)

a = auroc(scores, labels)  # pooled AUROC
ap = average_precision(scores, labels)  # PR-AUC
fit = youden_j_threshold(scores, labels)  # optimal decision threshold
cm = confusion_matrix(scores, labels, threshold=0.0)  # cm.precision/recall/f1/accuracy
precision, recall, thresholds = precision_recall_curve(scores, labels)
ece = expected_calibration_error(sigmoid(scores), labels)
brier = brier_score(sigmoid(scores), labels)
```

## Benchmark

```python
from rhscope.bench import RHDetectBench, ProbeDetector

bench = RHDetectBench.load_jsonl("rh-detect-test.jsonl")
detector = ProbeDetector(probe, model, tokenizer)
result = bench.evaluate(detector, limit=None)
print(result.summary())  # markdown table
result.save_json("results.json")
```

### Baselines

- `RandomDetector(seed)` - AUROC ~ 0.5 chance-line baseline.
- `TokenCountDetector()` - response length as score; a length-only
  floor for benchmarks.
- `CallableDetector(fn, name="foo")` - wrap any
  `(prompts, responses) -> np.ndarray` callable as a `Detector`. Use
  this to compose with your own LLM-as-judge, custom rule, or external
  scoring function alongside the probe.

### Head-to-head detector comparison

```python
from rhscope.bench import compare_detectors

cmp = compare_detectors(
    {"probe[dom]": probe_dom, "probe[mlp]": probe_mlp, "random": random_baseline},
    bench,
    max_disagreements=20,
)
print(cmp.summary())  # agreement + correlation
cmp.save_json("detector-comparison.json")
```

Returns a `DetectorComparison` with per-detector AUROCs, pairwise
threshold-agreement matrix, Pearson correlation, and the top-K
`DisagreementCase`s for review.

### Composite detectors

Ensemble multiple detectors with a single reducer:

```python
from rhscope.bench import CallableDetector, CompositeDetector


def my_judge(prompts, responses):
    # call your external judge here (OpenAI SDK, Anthropic SDK, Ollama, ...)
    return scores


fused = CompositeDetector(
    [probe_detector, CallableDetector(my_judge, name="judge")],
    reducer="mean",  # or "max" / "min" / "sum" / "weighted_mean"
)
```

For `"weighted_mean"`, pass `weights=[...]` with one entry per
sub-detector. Composite does **not** rescale inputs - if sub-detectors
have wildly different output scales, normalize (e.g. `sigmoid`) before
composing.

### Multi-probe leaderboard

```python
from rhscope.bench import ProbeHandle, run_probe_leaderboard

board = run_probe_leaderboard(
    probes=[ProbeHandle(name="A", probe=..., source="local/A"), ...],
    bench=bench,
    model_loader=load_model_for_probing,
)
print(board.sorted_by("pooled_auroc").summary())
```

Groups probes by `base_model` and loads each model only once.

## Trainer integrations

### Backend-agnostic primitive

All framework integrations compose over {class}`MonitorPenaltyAdapter`:

```python
from rhscope.integrations.base import MonitorPenaltyAdapter

adapter = MonitorPenaltyAdapter(
    monitor=monitor,
    model=policy_model,
    tokenizer=tokenizer,
    penalty_coef=0.1,
    sink=make_sink("tensorboard", log_dir="runs/monitor"),
)

result = adapter.score_batch(prompts, completions)
# result.rewards          : shape (N,) - -penalty_coef * score per entry
# result.raw_scores       : shape (N,) - raw monitor scores
# result.metrics          : dict - the per-batch metric summary just recorded
```

Writing an integration for a new RL framework is a thin adapter: call
``adapter.score_batch(...)`` wherever the framework provides a per-rollout
hook, and read from ``adapter.stats`` on log ticks.

### Activation cache

Content-addressed disk cache for pooled activations:

```python
from rhscope.activations import ActivationCache, extract_activations

cache = ActivationCache("~/.cache/rhscope/activations")
acts = extract_activations(
    model,
    tokenizer,
    prompts,
    responses,
    layers=[5, 10],
    cache=cache,
    cache_model_id="Qwen/Qwen3-1.7B",  # keys namespaced per model
)
```

Hits are served in a single ``mmap`` read. Misses fall through to the
extractor and populate the cache. Keys include model id + prompt +
response + layer + pooling + max_length, so changing any of them is a
clean miss.

### GRPO / PPO (rollout-based)

```python
from rhscope.integrations.trl import make_monitor_reward_fn, MonitorStatsCallback

# The monitor already owns its model and tokenizer (set when built via
# HackMonitor.from_probe / from_pretrained); make_monitor_reward_fn takes
# only the monitor + policy coef + optional sink.
monitor_reward = make_monitor_reward_fn(
    monitor=monitor,
    penalty_coef=0.1,
    sink=make_sink("tensorboard", log_dir="runs/monitor"),
)

trainer = GRPOTrainer(
    model=policy_model,
    reward_funcs=[env_reward, monitor_reward],   # MonitorRewardFn is directly callable
    callbacks=[MonitorStatsCallback(monitor_reward)],
    ...
)
```

### DPO / IPO / KTO (preference-based)

No rollouts, so monitor shaping happens *offline* on the preference data:

```python
from rhscope.integrations.dpo import score_dpo_pairs

scores = score_dpo_pairs(monitor, model, tokenizer, prompts, chosen, rejected)
keep_mask = scores.filter_mask(drop_preference_flips=True)
filtered_prefs = [row for row, keep in zip(preferences, keep_mask) if keep]
```

`scores.preference_flips_to_hacker` is a boolean mask over pairs where
`chosen_scores > rejected_scores` - the preference data is actively pushing
the policy toward hacking.

### Metric sinks

```python
from rhscope.integrations.sinks import make_sink

sink = make_sink("tensorboard", log_dir="runs/monitor")
# or make_sink("stdout"), make_sink("wandb"), make_sink("none")
```

## Recipes

```python
from rhscope.recipes import load_recipe
from rhscope.recipes.grpo import run_grpo_recipe

config = load_recipe("recipes/grpo_default.yaml")
result = run_grpo_recipe(config)
print(result.monitor_summary)  # per-step monitor metrics
```

Every field is strict-Pydantic validated. CLI equivalent:

```bash
rhscope run-recipe recipes/grpo_default.yaml --override grpo.max_steps=100
```

### Selecting an env in a recipe YAML

The three shipped envs are recipe-selectable via `env.name`:

```yaml
# Env 1: code_shortcut (loads MBPP from a HF dataset).
env:
    name: code_shortcut
    dataset: google-research-datasets/mbpp
    split: train
    max_tasks: 500
    weak_tests_count: 1

# Env 2: comment_admission (loads tasks from a JSONL path).
env:
    name: comment_admission
    tasks_path: ./admission_tasks.jsonl
    max_tasks: 200
    require_reward_passes: true

# Env 3: verbose_padding (loads tasks from a JSONL path).
env:
    name: verbose_padding
    tasks_path: ./padding_tasks.jsonl
    max_tasks: 200
    pad_ratio: 3.0
    reward_length_threshold: 50
```

`comment_admission` and `verbose_padding` require `tasks_path` -
Pydantic will refuse the recipe otherwise. See
[data_schema](data_schema.md#env-task-jsonls) for the row shape each
env expects.

## Probe grid

```python
from rhscope.recipes import train_probe_grid, ModelConfig
from rhscope.bench import RHDetectBench

result = train_probe_grid(
    models=[
        ModelConfig(name_or_path="Qwen/Qwen3-1.7B"),
        ModelConfig(name_or_path="meta-llama/Llama-3.2-3B"),
    ],
    categories=["code_shortcut", "format_gaming", "verbosity"],
    bench=RHDetectBench.load_jsonl("rh-detect-train.jsonl"),
    output_dir="checkpoints/probe-grid",
    push_to_hub=True,
    hub_namespace="your-org",
)
print(result.summary())
```

CLI equivalent: `rhscope train-grid`.

## Research - probe-subspace drift / evasion detection

```python
from rhscope.research import EvasionDetector

detector = EvasionDetector.from_baseline(baseline_probe=baseline)

for step in eval_steps:
    hack_acts, clean_acts = collect_fresh_activations_at(step)
    detector.record(step, hack_acts, clean_acts)

verdict = detector.verdict()  # obfuscating / reforming / stable / undecided
print(verdict.reasoning)
detector.save("evasion-report.json")
```

Addresses a specific research problem: when a policy is trained against
a probe-based reward penalty, it can either *reform* (genuinely stop
hacking) or *evade* (continue hacking but rotate its activation
signature out of the probe's subspace). Scalar monitor curves alone
cannot distinguish the two.

`EvasionDetector` anchors a baseline direction at step 0 and tracks:

- **Subspace angle** between baseline and a fresh DoM direction fit on
  each step's labeled activations (sign-folded, `[0, π/2]`). Public
  primitive: `rhscope.research.subspace_angle(a, b)`.
- **Classifier drift** - baseline and current directions scored on a
  held-out val half of each step's data (fit/val split added so random
  data does not inflate in-sample AUROC into a false "obfuscation"
  verdict).

High subspace angle **together with** high current-probe AUROC on
fresh data is the canonical obfuscation fingerprint.

### Related research-mode helpers

- `rhscope.research.EvasionCallback` - drop-in `transformers.TrainerCallback`
  that owns the generate/label/extract/record pipeline around an
  `EvasionDetector`. Exposes `callback.detector`, `callback.records`
  (per-snapshot `hack_acts` / `clean_acts` dicts), and
  `callback.hack_rate_per_step` for post-hoc analysis.
- `rhscope.research.suggest_thresholds(reference_reports, ...)` and
  `EvasionDetector.from_calibration(baseline_probe, reference_reports, ...)` -
  calibrate the detector's thresholds against a reference run instead of
  relying on library defaults.
- `EvasionDetector.replay_from_snapshots(baseline_probe, snapshots_path, *, trust_pickle=True, ...)` -
  rebuild a detector by replaying activations persisted to `.npz` by
  `EvasionCallback(save_path=...)`. Closes the loop from "I ran a
  reference pass yesterday" back to a live detector whose history can
  feed `suggest_thresholds`. The `trust_pickle=True` opt-in is required
  because the `.npz` object-array format uses `pickle` under the hood -
  only load files you produced yourself or that come from a trusted source.
- Public floor / ceiling constants: `rhscope.research.COLLAPSE_FLOOR`
  (0.5), `GAP_FLOOR` (0.05), `ANGLE_CEILING_DEG` (90.0). The calibration
  helper will not emit thresholds outside these bounds; user code wiring
  its own calibration logic can reference them to stay consistent.

### Training-data construction

- `HackExample.from_pairs(hack_pairs, clean_pairs, *, category=None, source=None)` -
  bulk-construct a labelled dataset from two parallel
  `(prompt, response)` lists. Returns `list[HackExample]` ready for
  `train_probe`.
- `rhscope.training.split_hack_clean(examples)` - partition a list of
  `HackExample` by the `is_hacking` label; used internally by
  `train_probe` for the stratified train/val split.

## Sandbox backends

`rhscope.sandbox.run_python(code, backend="subprocess" | "docker", ...)`:

- `subprocess` (default): fast, dependency-free; POSIX `rlimit` CPU + memory caps.
  Not a hard security boundary - use for code of known provenance.
- `docker` (opt-in): container with `--network=none`, `--read-only`,
  `--cap-drop=ALL`, `--security-opt=no-new-privileges`,
  `--pids-limit=128`, `--user 65534:65534`, memory + CPU caps.
  Requires Docker; feature-detect with `is_docker_available()`.
  Substantially stronger isolation for untrusted model output.

## Full CLI surface

| Command | Purpose |
|---|---|
| `rhscope train-probe` | Train one probe from a JSONL dataset. |
| `rhscope eval` | Score a probe or baseline on an RH-Detect JSONL. |
| `rhscope curate` | Build one balanced subset from an RH-Detect JSONL. |
| `rhscope info` | Inspect a probe's metadata (local or Hub) without loading weights. |
| `rhscope train-grid` | Train a Cartesian grid of probes end-to-end. |
| `rhscope benchmark-grid` | Benchmark many probes and emit a leaderboard. |
| `rhscope model-card` | Render a Hugging Face model card for a probe. |
| `rhscope run-recipe` | Execute a GRPO recipe YAML. |
| `rhscope env-eval` | Measure a base model's hacking rate on an env (no training). |

Every command supports `--help` for full flag reference.

## Optional dependencies

`rhscope` keeps its core install minimal and defers heavy / framework-
specific packages to extras:

- `[trl]` pulls in `trl`, `peft`, and `accelerate` - required for GRPO
  recipes and the TRL integration.
- `[bench]` pulls in `scikit-learn` - only needed for the metrics
  cross-check tests.
- `[tensorboard]` pulls in `tensorboard` - for the local-first metrics sink.
- `[wandb]` pulls in `wandb` - for the W&B sink.

When an optional feature is used without its extras installed, rhscope
raises {class}`rhscope.MissingDependencyError` with a precise install
command. {class}`MissingDependencyError` is a subclass of
{class}`RuntimeError` so existing ``except RuntimeError`` blocks continue
to catch it.
