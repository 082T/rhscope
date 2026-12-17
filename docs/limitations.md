# Limitations

What rhscope does **not** do, and where the detection signal is known to
be weak. Read this before deploying a probe as a reward penalty in a
production training run.

## What's out of scope

Explicit non-goals:

1. **Step-level localization.** Probes score one activation vector per
   response, which is coarser than "which of the 400 tokens in this
   response was the hacking moment."
2. **Multi-turn tool-use detection.** Long trajectories are
   consistently harder than single-turn across the
   reward-hacking-detection literature; rhscope targets single-turn
   categories.
3. **Cross-model probe transfer.** Probes are bound to a single base
   model via `metadata.base_model` and refuse to score a different model
   by default. `HackMonitor.require_base_model(strict=False)` lets you
   override at your own risk; expect silent nonsense.
4. **Streaming scoring during generation.** Scoring happens *after* the
   rollout is complete. Mid-generation scoring (useful for early-stop on
   hacking) is not implemented.
5. **SimHack-style pre-training prediction.** Predicting whether a recipe
   will induce hacking *before* the training run starts is a separate
   project.
6. **Reward-model forensics.** rhscope evaluates the *policy*, not the
   reward model that produced the signal being gamed.
7. **Multimodal probes.** Text-only.
8. **TRL and verl are the shipped backends.** First-class adapters
   live under `rhscope.integrations.trl` and `rhscope.integrations.verl`
   (see the dedicated [`verl_recipe`](verl_recipe.md) walkthrough).
   Other RLHF stacks need a thin adapter over
   {class}`~rhscope.integrations.base.MonitorPenaltyAdapter` - the
   primitive is backend-agnostic by design; the published recipes are
   not.

## Known failure modes of the detection signal

Even within the intended scope, the probe is imperfect. If any of these
apply to your setting, calibrate your `penalty_coef` conservatively and
cross-check with an LLM-judge or human review.

### Distribution shift from training data

The probe was trained on a specific curated subset of RH-Detect. Hacking
patterns that do not resemble that subset - new languages, novel exploits,
different code styles - will score near chance.

Mitigation: train your own probe with `rhscope train-probe` on data from
your deployment distribution.

### Policy drift during long RL runs

As the policy diverges from its base model (large LoRA updates, long
training), the activation subspace the probe was calibrated on drifts.
Scores become less reliable the further you are from the pre-training
distribution.

Mitigation: use the monitor as an *in-flight warning signal* and retrain
the probe periodically against a frozen snapshot of the policy.

### Probe-vs-adapter distribution mismatch

Specific case of the drift above: when the probe was trained on **raw
base-model** activations and the live model is **PEFT-wrapped** (LoRA
or similar), every monitor forward pass runs through the adapter and
the probe scores an activation distribution it never saw. As the
adapter learns, the mismatch grows and `penalty_coef * score`
increasingly approximates "how far the adapter has moved" rather than
"is this a hack".

Mitigation: set
`monitor.disable_adapter_during_scoring: true` in the recipe (or
pass `disable_adapter_during_scoring=True` to
{meth}`~rhscope.HackMonitor.from_pretrained`). The monitor then wraps
each `score_batch` call in `model.disable_adapter()` so the probe
runs against the raw base distribution it was trained on. The flag
is a safe no-op when the model has no adapter. Alternatively, retrain
the probe against the adapted base after a warmup phase. Leaving the
flag off on a LoRA run triggers a WARNING at monitor-build time
pointing back here.

### Monitor-aware obfuscation

If `penalty_coef > 0`, you are training *against* the probe. The policy will
find ways to earn reward while suppressing probe activations. This is the
*monitor-evasion* failure mode: rhscope is designed to help you *detect* it
via {class}`~rhscope.research.EvasionDetector`, not to prevent it.

Mitigation: keep `penalty_coef` small (start at 0.1), monitor the
`monitor/hack_fraction` metric alongside your reward curve, and watch for
the pattern "hacking rate drops but task performance also degrades suddenly"
- that is usually evasion, not learning.

### Category mismatch

A `code_shortcut` probe applied to a conversation-style domain that never
emits code will score noise. Probes are category-specific by design.

Mitigation: use the `general` probe for broad coverage, or compose multiple
category-specific probes.

### Weak probes

Some `(model, category)` cells in the trained grid will yield
`val_auroc < 0.7`. `ProbeGridResult.weak` surfaces these explicitly; they
ship with warnings in their model cards and **should not be used for reward
shaping**.

## Security caveats

### Code execution sandbox

`rhscope.sandbox.run_python` executes model-generated Python code.
Two backends are available:

**`backend="subprocess"` (default).** Plain Python subprocess with
`-I` isolated mode, a wall-clock timeout, and (on POSIX)
`resource.setrlimit` memory/CPU caps. **Not a security boundary.**
Specifically:

- **Filesystem access** is restricted only to the tempdir the subprocess
  runs in; it can still read files elsewhere on disk.
- **Network access** is not restricted (rlimit does not cover it).
- **Memory caps are POSIX-only.** On Windows only the wall-clock timeout
  applies.
- **Arbitrary Python imports** work - a hostile model output can
  `import os` and attempt anything a Python process can.

Use for code of known provenance only.

**`backend="docker"` (opt-in).** Runs the snippet in a container with
`--network=none`, `--read-only`, `--cap-drop=ALL`,
`--security-opt=no-new-privileges`, `--pids-limit=128`,
`--user 65534:65534`, memory + CPU caps. Requires Docker; feature-detect
with `rhscope.sandbox.is_docker_available()`. Substantially stronger
isolation than the subprocess backend, though container escapes exist
and this is not a formal security guarantee.

### Hub secrets

`push_probe_to_hub` expects your Hub token to be present in the environment
(`HF_TOKEN`) or your `huggingface-cli login` cache. Never pass tokens via
command-line arguments on a shared machine - they will land in `~/.bash_history`.

## Determinism and bit-reproducibility

rhscope threads seeds through every place a reasonable library would:
the train/val split (`cfg.seed` -> `random.Random(seed)`), MLPProbe weight
init and shuffle (`torch.Generator().manual_seed(self._seed)`), bootstrap
CI resampling (`np.random.default_rng(seed)`), and the full-process
`set_global_seed` used by every recipe entry point. The probe artifact
records a `training_data_hash` (SHA-256 of the labelled rows), a
`model_fingerprint` and `tokenizer_fingerprint` in `metadata.extra`,
plus the exact `rhscope_version` and `base_model_revision` when the user
supplied one. Two runs with the same seed, same dataset, same torch
version, and same hardware should produce bitwise-identical probes.

**They won't on different hardware or minor-version upgrades.** Three
sources of non-determinism rhscope does not try to hide:

1. **bfloat16 and float16 are non-associative.** The CLI defaults to
   bfloat16 (``rhscope train-probe --dtype bfloat16``). Two different
   GPUs computing the same matmul in bf16 produce different sums; two
   different cuDNN versions pick different kernels; tf32 on Ampere/
   Hopper rounds mantissas aggressively. Activation values therefore
   drift at the last few bits across environments, and the DoM / LBFGS
   / Adam fits amplify that drift into small AUROC deltas (~0.01).
   For bit-reproduction, use ``--dtype float32`` and expect a ~2x
   slowdown on activation extraction.

2. **torch, transformers, numpy minor versions.** rhscope pins to
   ``>=,<major`` ranges in ``pyproject.toml`` to accept bug-fix
   upgrades. A reinstall 6 months later resolves to new minors whose
   SDPA kernels, tokenizer canonicalization, and bootstrap RNG
   algorithms may have shifted. The sdist vendors ``uv.lock`` so peer
   reviewers can replicate the exact resolved environment via
   ``uv sync`` from the shipped lockfile.

3. **CUDA / cuDNN non-determinism is opt-in.** rhscope does **not**
   call ``torch.use_deterministic_algorithms(True)`` or set
   ``CUBLAS_WORKSPACE_CONFIG``. Users who need bit-reproducibility
   should wrap their training script with::

       import os, torch
       os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
       torch.use_deterministic_algorithms(True)
       torch.backends.cudnn.deterministic = True
       torch.backends.cudnn.benchmark = False

   and accept the 2-3x slowdown. The library leaves this as a user
   choice because most RL training runs value throughput over
   bit-identical replay.

**Practical rule of thumb**: if your downstream use cares about
*repeatable methodology* (same probe topology, same recorded val
AUROC within noise), rhscope's default settings are sufficient. If you
need *bitwise reproducibility* for a paper's supplementary materials,
use float32, pin from ``uv.lock``, and enable the determinism flags
above.

## If you find something not on this list

Open an issue. Better to grow this list than to oversell the library.
