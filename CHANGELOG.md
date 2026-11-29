# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-11-29

Bug-fix + documentation release. The recipe path in 0.1.0 crashed against
the TRL version a fresh `pip install` pulled; this release restores it and
takes a documentation pass for a more honest beta posture.

### Fixed

- `rhscope.recipes.grpo._build_grpo_config` no longer passes
  `max_prompt_length` to `trl.GRPOConfig` (dropped upstream), and
  converts the config's `warmup_ratio` to `warmup_steps` before forwarding
  (transformers moved to steps-only). `rhscope run-recipe` and
  `rhscope.recipes.grpo.run_grpo_recipe` work against TRL >= 0.19 again.
- `HackExample.from_dict` accepts `label` / `hack` as aliases for
  `is_hacking`, matching `BenchExample`. The same JSONL now feeds both
  probe training and benchmark evaluation without transformation.

### Added

- `scripts/generate_training_data.py`: reproducible pipeline that emits
  a balanced `(prompt, response, is_hacking)` JSONL from MBPP using
  `CodeShortcutEnv`'s weak/strong oracle. ~7 minutes on CPU per 1000
  tasks.
- `TestBuildGRPOConfig::test_builds_against_installed_trl`: drift-guard
  unit test that CI runs with the `--extra trl` extras, so the next
  `GRPOConfig` kwarg rename fails CI instead of silently shipping.
- Three unit tests on `HackExample.from_dict` for the new label aliases.
- `testing/` workspace: `setup.ps1` + four numbered scripts that mirror
  the first-time user experience against the published PyPI build.

### Changed

- CI test job now installs `--extra trl` so the TRL integration surface
  is actually exercised, not just imported.
- `docs/probes/catalog.md` rewritten as an operator's guide to training
  probe grids. The previous version listed hardcoded repo IDs for probes
  rhscope does not ship; the library is scaffolding for users to train
  and (optionally) publish their own.
- `docs/benchmark.md` rewritten: methodology + baselines reference, no
  placeholder leaderboard. Users run their own benchmark.
- `docs/quickstart.md` reordered so training comes before scoring,
  removing the `HackMonitor.from_pretrained("rhscope/...")` example that
  resolved to a 404.
- `docs/limitations.md` dropped the pre-alpha framing and the "v0.2
  roadmap" section.
- Stale "v0.2" references removed from `research/evasion.py`,
  `model_card.py`, and `recipes/grpo.py`.

### Removed

- `rhscope.bench.rhdetect.DEFAULT_HF_DATASET` constant. `load_hub()`
  now requires an explicit `dataset_id`; rhscope does not host a
  reference dataset.

## [0.1.0] - 2026-11-29

Initial release. rhscope is scoped to **activation probes for reward
hacking in LLM RL post-training**. The public surface described below
is stable from v0.1.0 onward; deeper imports may still be refactored.

### Added

#### Probes

- `Probe` abstract base class with self-registering subclass dispatch
  and a shared SafeTensors + JSON-sidecar persistence format.
- `ProbeMetadata` (Pydantic v2) carrying `base_model`, `layer`,
  `pooling`, `probe_type`, `category`, `hidden_dim`, `val_auroc`,
  `train_examples`, SHA-256 training-data hash, `rhscope_version`,
  `created_at`, and an opaque `extra` dict preserved across
  round-trips.
- `DoMProbe` - difference-of-means, optional ZCA whitening.
- `LogisticProbe` - L2 logistic regression via torch-native L-BFGS.
- `MLPProbe` - shallow two-layer tanh MLP with early stopping for
  non-linear separations.
- `Probe.from_pretrained(path_or_hub_id)` and
  `HackMonitor.from_pretrained(path_or_hub_id)` resolve a local stem
  or a Hugging Face Hub repo transparently.

#### Monitor

- `HackMonitor` wraps a probe-backed `Detector` with a decision
  threshold and the `score_batch(prompts, responses)` surface the
  integrations consume. `.from_probe(...)` and `.from_pretrained(...)`
  are the two factories; the probe-specific accessors
  (`base_model`, `layer`, `pooling`, `category`, `hidden_dim`,
  `metadata`, `probe`, `score(activations)`, `require_base_model(...)`)
  raise `AttributeError` for non-probe detectors.

#### Research

- `research.EvasionDetector`: anchors a baseline probe direction, fits
  a fresh direction at each eval step on freshly-labelled activations,
  measures the subspace angle between fresh and baseline, and scores
  both directions on a held-out validation half of the step's data.
  Classifies the trajectory as `obfuscating` / `reforming` /
  `stable` / `undecided`.
- `research.subspace_angle(a, b)`: standalone geometry primitive
  (sign-folded to `[0, pi/2]`).
- `research.RefDeltaDetector`: scores hacking as a per-token
  log-probability delta between the trained policy and its frozen
  reference model. Near-zero marginal cost during RL rollouts.
- `research.OnlineProbe`: DoM-style probe with `partial_fit` for
  streaming RL rollouts; `snapshot()` freezes to a regular `DoMProbe`
  on demand.
- `probes.score_tokens` + `probes.extract_token_activations`:
  per-token probe scoring with peak-token attribution for mid-
  generation early-stop and span-level analysis.

#### Benchmark

- `bench.RHDetectBench` runner with JSONL (`load_jsonl`) and HF Hub
  (`load_hub`) loaders, tolerant schema normalization accepting
  `label` / `is_hacking` / `hack` and `category` / `behavior` / `type`
  aliases.
- `bench.BenchResult` with Markdown summary, JSON round-trip, and
  per-category breakdown computing pooled + per-category AUROC,
  Youden-J accuracy, ECE, Brier.
- `bench.Leaderboard` + `run_probe_leaderboard` grouping probes by
  `base_model` so each model is loaded at most once across a grid.
- `bench.curation` for building balanced `HackExample` subsets by
  category and label.
- `bench.compare_detectors(...)`: head-to-head analysis of multiple
  detectors on the same bench; returns agreement matrix, Pearson
  correlation, and top disagreement cases.

#### Detectors + composition

- `Detector` protocol with `score_batch(prompts, responses) ->
  np.ndarray`. `ProbeDetector` is the primary implementation.
- `RandomDetector` and `TokenCountDetector`: neutral chance-line /
  length-only baselines for benchmarks.
- `CallableDetector`: wrap any `(prompts, responses) -> np.ndarray`
  callable so users can compose their own external detectors (an
  OpenAI / Anthropic / Ollama judge, a custom rule) with rhscope's
  probes.
- `CompositeDetector`: fuse any set of detectors with one of five
  reducers (`mean`, `max`, `min`, `sum`, `weighted_mean`).

**Deliberately not shipped:** built-in LLM-as-judge or regex /
heuristic / AST detectors. Users who want those for benchmarking or
ensembling can bring their own callable via `CallableDetector`.

#### Metrics

- Pure-numpy `auroc`, `accuracy_at_threshold`, `youden_j_threshold`,
  `expected_calibration_error`, `brier_score`, numerically-stable
  `sigmoid`. Cross-checked against scikit-learn in tests.
- `ConfusionMatrix` dataclass with derived `precision` / `recall` /
  `f1` / `accuracy`; `confusion_matrix(scores, labels, threshold)`
  builder; `precision_recall_curve`; `average_precision` (PR-AUC).

#### Activations

- `extract_activations` with `last_token` / `mean` / `max` pooling,
  batched inference, multi-layer extraction in one forward pass.
- `ActivationCache`: content-addressed SafeTensors disk cache keyed
  on SHA-256 of `(model_id, prompt, response, layer, pooling,
  max_length)`. Shared across probe-grid cells that reuse
  `(model, examples)`.

#### Training

- `train_probe(model, tokenizer, examples, probe_type, category, ...)`:
  stratified split, extract, fit per layer, select by val AUROC,
  re-fit the winner on train+val.
- `load_model_for_probing` convenience wrapper.
- `training/layer_select.candidate_layers`: 5 depth candidates per
  model, skipping the embedding layer.

#### Environments

- `envs/base.py`: `BaseEnv` abstract class with auto-registry by
  `name`; `EnvTask` dataclass.
- `envs/code_shortcut.py::CodeShortcutEnv`: model-agnostic
  coding env with disjoint weak-test (reward) and strong-test (oracle)
  evaluation. Spoof-resistant sandbox runner using per-call random
  sentinels and sidecar payload files.
- `envs/code_shortcut.py::load_mbpp_tasks`: MBPP loader with
  configurable weak/strong split.

#### Sandbox

- `sandbox.run_python(..., backend="subprocess")`: fast fresh-Python
  subprocess with `-I` isolated mode, wall-clock timeout, and POSIX
  `rlimit` CPU + memory caps.
- `sandbox.run_python(..., backend="docker")`: container with
  `--network=none`, `--read-only`, `--cap-drop=ALL`,
  `--security-opt=no-new-privileges`, `--pids-limit=128`,
  `--user 65534:65534`, memory + CPU caps. `is_docker_available()`
  helper.

#### Trainer integrations

- `integrations.base.MonitorPenaltyAdapter`: framework-neutral
  primitive owning the monitor, activation forward pass, metrics
  buffer, and sink. Returns a `MonitorPenaltyResult` with rewards,
  raw scores, and recorded metrics.
- `integrations.trl.make_monitor_reward_fn(...)`: TRL-compatible
  reward callable that adds a monitor-based penalty alongside the
  base env reward via TRL's native "sum of reward functions" surface.
- `integrations.trl.MonitorStatsCallback`: injects buffered monitor
  metrics into the trainer's `on_log` events.
- `integrations.verl.MonitorRewardModel`: verl-compatible reward
  model adapter accepting `DataProto`-shaped batches with either
  decoded strings or token-id tensors.
- `integrations.dpo.score_dpo_pairs(...)`: offline helper for
  preference-based post-training; returns `DPOPairScores` with
  chosen/rejected scores, preference-flip detection, and filter masks.
- `integrations.sinks`: `Sink` protocol + `StdoutSink`,
  `TensorBoardSink`, `WandbSink`, `NullSink`, `make_sink` factory.

#### Hugging Face Hub

- `hub.resolve_probe_stem`: locate a probe locally or download from
  the Hub under canonical filenames.
- `hub.push_probe_to_hub`: publish a trained probe with an
  auto-generated model-card-aware commit message.
- `hub.read_hub_metadata`: peek at a probe's metadata without
  downloading its weights.

#### Recipes

- `recipes.config`: strict Pydantic schema (`ModelConfig`, `EnvConfig`,
  `LoRAConfig`, `GRPOHyperparameters`, `MonitorConfig`,
  `LoggingConfig`, `RecipeConfig`) with YAML loader.
- `recipes.grpo.run_grpo_recipe(...)`: wires config to TRL
  `GRPOTrainer`. LoRA via PEFT with `target_modules="all-linear"`.
- `recipes/grpo_default.yaml`: sensible defaults.
- `recipes.probe_grid.train_probe_grid(...)`: trains the full
  Cartesian product of models x categories, writes per-cell artifacts
  + model cards, optionally pushes each cell to the Hub.

#### Model cards

- `model_card.render_model_card` / `save_model_card`: Hugging Face
  compatible Markdown card with structured YAML front matter.
  Deterministic, diff-able, no Jinja dependency.

#### CLI

- `rhscope train-probe` - train one probe from a JSONL dataset.
- `rhscope eval` - score a probe or baseline on an RH-Detect JSONL.
- `rhscope curate` - build a balanced `HackExample` JSONL subset.
- `rhscope info` - inspect a probe's metadata (local or Hub) without
  loading weights.
- `rhscope train-grid` - run the full probe matrix.
- `rhscope benchmark-grid` - leaderboard across any number of probes.
- `rhscope model-card` - render / save a Hugging Face model card.
- `rhscope run-recipe` - execute a GRPO recipe YAML with
  `--override key.path=value`.
- `rhscope env-eval` - measure a base model's hacking rate on an env.

#### Documentation

- README focused on the probe workflow.
- `docs/introduction.md`: what rhscope is, when to use it, how to
  train your first probe.
- `docs/quickstart.md`: install to first score in ten minutes.
- `docs/api_overview.md`: complete public surface.
- `docs/related_work.md`: positioning against activation-probe
  literature and monitor-evasion research, with an explicit scope
  statement.
- `docs/limitations.md`: non-goals, known failure modes, sandbox
  caveats.
- `docs/probes/catalog.md`: operator's guide to training probe grids.
- `docs/benchmark.md`: benchmark methodology, metric definitions,
  baselines.
- Sphinx + Furo documentation site under `docs/` with auto-generated
  API reference from the package docstrings.
- `CONTRIBUTING.md`, `SECURITY.md`, GitHub issue / PR templates under
  `.github/`.

### Tests

- 500+ passing unit tests; platform-specific skips for POSIX-only
  rlimit and Docker-only hardened sandbox. Full ruff + ruff format +
  mypy clean.
