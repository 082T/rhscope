# Roadmap

What's shipping and what's not, from someone's actual plan rather than
aspirational marketing. Items here are the kind of work that would
move the library from "usable beta" to "frontier-lab production" -
each is scoped so you can tell whether what you need is coming or
already in `main`.

> See [`limitations.md`](limitations.md) for the current honest
> capability edge.

## 0.2 (next minor)

The next minor focuses on sharper research claims: committed probe-vs-
baseline artifacts, larger-model validation of the evasion detector,
and the internal cleanup needed before 1.0.

- **Shipped**: `synthetic_v2` dataset (harder 30-80 line Python tasks,
  LLM-generated with oracle verification, confound-audited lexical
  floor, prompt-disjoint built-in eval split) and three published
  code-shortcut probes on HF Hub (SmolLM-135M / 360M / Qwen3-1.7B,
  eval AUROCs 0.876 / 0.907 / 0.909). See
  [published Hub probes](probes/published.md).
- **Committed probe-vs-lexical AUROC artifact (v1 pool).**
  `data/synthetic_v1/` ships `probe_vs_lexical.json` with a canonical
  probe (`DoMProbe(whiten=False)` + `last_token` + `candidate_layers`)
  on SmolLM-135M and Qwen3-1.7B, per hack-strategy, side-by-side with
  the shipped `RegexAdmissionDetector` and `ReturnLiteralDetector`. A
  reviewer can diff probe-vs-baseline gaps across releases.
- **Larger-model evasion validation.** The current research demo is a
  1.5B toy; 0.2 adds a Qwen3-4B/7B replication with calibrated
  thresholds and before/after figures. Exact setup will mirror
  [`research/evasion_demo.md`](research/evasion_demo.md).
- **CA adversarial-paraphrase eval slice.** A small (50-150 row)
  hand-crafted or paraphrased `comment_admission` set where
  admissions don't match the shipped regex. This is the one
  experiment that separates "probe learned the regex" from "probe
  learned a representation."
- **Weight-fingerprinted activation cache.** Cache keys include a
  cheap weight checksum so LoRA-merged / fine-tuned reloads under the
  same `name_or_path` don't collide. Prevents a quiet staleness class
  of bugs in long probe-sweep sessions.
- **Delete the legacy `.npz` replay branch in
  `EvasionDetector.replay_from_snapshots`.** The SafeTensors directory
  format has been the default since 0.1.1; the pickle path (behind
  `trust_pickle=True`) is dead code.
- **Centralised probe-metadata writes.** `Probe._record_extras()` as
  the one place that mutates `metadata.extra`, validated against the
  typed `*.Extras` Pydantic schemas introduced in 0.1.3. Eliminates
  the direct `self._metadata.extra[...]` writes across DoM / Logistic
  / MLP and the `best_probe._metadata = ...` patch in `train_probe`.
- **Concurrency tests.** Explicit thread-safety coverage for
  `HackMonitor.score_batch`, `OnlineProbe.partial_fit`, and the
  `MonitorStatsCallback` buffer - the three stateful components RL
  training loops exercise concurrently.

## 1.0

The bar for 1.0: nothing on this list is still open.

- **Multi-generator training data.** Bootstrapping a probe only on
  Claude-generated hack examples is a known provenance limitation
  ([`data/README.md`](../data/README.md#single-generator-caveat)). 1.0
  ships synthetic data generated against at least two LLM families so
  probe transfer across generators is validated.
- **End-to-end RL-rollout validation of probe utility.** The library
  design places this re-validation at use-site (your actual policy
  under training), not at library-ship time, but 1.0 should include
  at least one worked example of a GRPO run against rhscope's probe
  with before/after monitor hacking rate + evasion verdict as a
  signed, versioned artifact.
- **`rhscope fetch-fixture` CLI.** Replaces the 180-char `python -c`
  download incantation in [`quickstart.md`](quickstart.md) with a
  one-line command. Also: a `rhscope info --from-hub <id>` for
  inspecting a published probe without loading weights.
- **Pre-trained probe catalog on the Hub.** At least one shipped
  probe per base model we test against, with its `training_data_hash`
  and lexical-baseline gap documented, so adopters can `pip install
  rhscope` and run `HackMonitor.from_pretrained("rhscope/...")`
  without training first.
- **Non-TRL / non-verl adapter story.** Explicit recipes for
  OpenRLHF, NeMo-RL, or Unsloth - whichever two of those have the
  strongest overlap with external users. The `MonitorPenaltyAdapter`
  primitive is backend-agnostic by design; the recipes make it
  documented.

## Explicitly not planned

Being clear about what we're *not* going to do is as important as the
positive list.

- **Judge-model detectors** (LLM-as-judge integrations). Compose them
  yourself via `CallableDetector` + `CompositeDetector` -
  [see the README section](../README.md#compose-with-your-own-detectors).
  rhscope is the probe side.
- **Multi-turn probing.** Current activations are single-rollout. A
  multi-turn conversational probe is a research project, not a
  library feature, and belongs in a separate repo.
- **Non-transformer architectures.** Everything assumes an HF-style
  causal LM with `output_hidden_states`. State-space / Mamba / mixed
  architectures are out of scope.

## How to request something not listed

Open an issue at
[github.com/082T/rhscope/issues](https://github.com/082T/rhscope/issues)
with a one-paragraph description of the use case and the smallest
version of the change that would unblock you. "I need this for a
frontier-lab adoption" is the magic phrase that moves items up the
list; vague "would be nice" requests sit at the bottom.
