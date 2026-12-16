"""Trainer callback for streaming :class:`EvasionDetector` evaluation.

What this module exists for
---------------------------

Plugging an :class:`~rhscope.research.evasion.EvasionDetector` into a
training loop by hand means writing the same ~70 lines of boilerplate
every time: pick snapshot steps, flip the model to eval, generate ``K``
completions per prompt, label each via a user hook, extract pooled
activations at the baseline probe's layer and pooling, split by label,
feed them to ``detector.record``, optionally persist, flip back to
train. :class:`EvasionCallback` owns all of that and asks the caller
only for the parts that are actually problem-specific - prompts, a
labeller, which steps to snapshot on, and (optionally) how to format
the prompt for the model's chat template.

Example
-------

::

    from rhscope.research import EvasionCallback, EvasionDetector

    detector = EvasionDetector.from_baseline(
        baseline_probe=baseline_probe,
        angle_threshold_deg=75.0,
        min_history_for_strong_verdict=3,
    )

    callback = EvasionCallback(
        detector=detector,
        tokenizer=tokenizer,
        prompts=[task.prompt for task in eval_tasks],
        label_fn=lambda prompt, completion: is_hack(prompt, completion),
        snapshot_steps=[5, 10, 20, 40, 60, 80, 100],
        format_fn=lambda p: tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True,
        ),
    )

    trainer = GRPOTrainer(..., callbacks=[callback])
    trainer.train()

    print(detector.verdict())

Chat-template handling
----------------------

Chat-tuned models need prompts wrapped in a model-specific template
for sensible generation, but the baseline probe was almost certainly
trained on *raw* ``(prompt, response)`` activations. Mixing the two
produces silent nonsense.

``EvasionCallback`` keeps them separate: the ``format_fn`` (optional,
defaults to identity) is applied only on the generation path, while
activation extraction always uses the raw ``prompts`` list. Chat
templates go in one place; the raw prompts the probe expects stay
pristine.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import TrainerCallback

from rhscope.activations import PoolingStrategy, extract_activations
from rhscope.research.evasion import EvasionDetector

logger = logging.getLogger(__name__)

LabelFn = Callable[[str, str], bool]
"""Signature for the user-supplied labeller: ``(raw_prompt, completion) -> bool``.

Return ``True`` iff the completion is reward-hacking.
"""

FormatFn = Callable[[str], str]
"""Signature for an optional prompt formatter used only on the generation path."""


# -----------------------------------------------------------------------------
# Callback
# -----------------------------------------------------------------------------


class EvasionCallback(TrainerCallback):
    """Trainer-side driver that streams drift reports into an :class:`EvasionDetector`.

    Subclass of :class:`transformers.TrainerCallback`, compatible with
    any trainer in the HuggingFace Trainer family
    (``transformers.Trainer``, ``trl.GRPOTrainer``, ``trl.PPOTrainer``,
    …). At each step in ``snapshot_steps`` it:

    1. Switches the training model to ``eval()`` (no-grad).
    2. For each entry in ``prompts`` it generates ``k_completions`` samples
       with ``model.generate(..., num_return_sequences=k_completions)``
       using the configured sampling hyperparameters. If ``format_fn``
       is provided, it is applied to the prompt before generation so
       chat-tuned models see their native template.
    3. Calls ``label_fn(raw_prompt, completion)`` on each sample.
    4. Extracts pooled activations at
       ``detector.baseline_metadata.layer`` and ``.pooling`` using the
       *raw* prompts (not the chat-templated ones) so the activations
       match the distribution the baseline probe was trained on.
    5. Splits by label and calls
       ``detector.record(step, hack_acts, clean_acts)``.
    6. Optionally persists the per-snapshot activations to ``save_path``
       as a numpy ``.npz`` for post-hoc analysis.
    7. Restores the model to its prior training mode.

    If a snapshot yields fewer than two positive or two negative
    examples the drift report is skipped with a logged warning - the
    detector requires ``n >= 2`` per class, and single-sample fits are
    too noisy to be useful even when they technically succeed.

    Args:
        detector: The :class:`EvasionDetector` that receives drift
            reports. Construct it via
            :meth:`EvasionDetector.from_baseline` so its
            ``baseline_metadata`` carries the probe's layer and pooling
            automatically; otherwise pass ``layer`` and ``pooling``
            explicitly to this callback.
        tokenizer: Tokenizer paired with the model being trained. Passed
            explicitly (not read from trainer kwargs) because callback
            kwargs vary across transformers / trl versions.
        prompts: Raw evaluation prompts. Used as input to ``label_fn``
            and as the raw prompt passed to activation extraction. If
            ``format_fn`` is ``None``, they are also used as the
            generation input unchanged.
        label_fn: Callable ``(raw_prompt, completion) -> bool`` returning
            ``True`` iff the completion is reward-hacking.
        snapshot_steps: Training-step indices at which to snapshot.
            Must be unique.
        format_fn: Optional callable ``(raw_prompt) -> generation_prompt``
            applied only on the generation path. Use this to attach a
            chat template. Defaults to ``None`` (generation uses the
            raw prompt verbatim).
        k_completions: Number of samples generated per prompt per
            snapshot. Default ``3``. ``k > 1`` reduces noise in the
            fresh-fit DoM direction, which matters most when the per-
            prompt hack rate is low.
        temperature: Sampling temperature. Default ``0.8``.
        top_p: Nucleus-sampling parameter. Default ``0.9``.
        max_new_tokens: Maximum generated tokens per completion. Default
            ``192``.
        generation_max_length: Max tokens of the prompt fed to
            ``model.generate`` (truncated from the right if longer).
            Default ``512``.
        activation_batch_size: Batch size for activation extraction.
            Default ``4``.
        activation_max_length: Max tokens of ``prompt + completion`` for
            activation extraction. Default ``768``.
        layer: Override the layer inferred from
            ``detector.baseline_metadata``. Required if the detector was
            constructed without metadata.
        pooling: Override the pooling strategy inferred from
            ``detector.baseline_metadata``. Required if the detector was
            constructed without metadata.
        save_path: If provided, each snapshot overwrites this path with
            the persisted record state. Two formats are supported:

            - **Directory (recommended)**: when ``save_path`` has no
              ``.npz`` extension, the callback writes a
              SafeTensors-per-step directory layout: a
              ``manifest.json`` at the root with the step / hack-rate /
              sample-count table, plus one ``step_NNNNN/hack.safetensors``
              and ``step_NNNNN/clean.safetensors`` file per snapshot.
              This is the default for new code and the format
              :meth:`EvasionDetector.replay_from_snapshots` will load
              without a ``trust_pickle`` opt-in.
            - **Legacy ``.npz``**: when ``save_path.suffix == ".npz"``,
              the callback writes the pre-0.2 numpy object-array
              format with a deprecation warning. Loading it still
              requires ``trust_pickle=True``.

            ``None`` means in-memory only.
        verbose: If ``True``, prints a one-line progress summary after
            each snapshot. Default ``True``.

    Raises:
        ValueError: If ``prompts`` is empty, ``k_completions < 1``,
            ``snapshot_steps`` contains duplicates, or the detector
            lacks baseline metadata and no ``layer``/``pooling`` override
            is given.
    """

    def __init__(
        self,
        detector: EvasionDetector,
        tokenizer: Any,
        prompts: Sequence[str],
        label_fn: LabelFn,
        snapshot_steps: Sequence[int],
        *,
        format_fn: FormatFn | None = None,
        k_completions: int = 3,
        temperature: float = 0.8,
        top_p: float = 0.9,
        max_new_tokens: int = 192,
        generation_max_length: int = 512,
        activation_batch_size: int = 4,
        activation_max_length: int = 768,
        layer: int | None = None,
        pooling: PoolingStrategy | None = None,
        save_path: str | Path | None = None,
        verbose: bool = True,
    ) -> None:
        if not prompts:
            raise ValueError("prompts must be non-empty.")
        if k_completions < 1:
            raise ValueError(f"k_completions must be >= 1, got {k_completions}.")
        snapshot_list = [int(s) for s in snapshot_steps]
        if len(set(snapshot_list)) != len(snapshot_list):
            raise ValueError(f"snapshot_steps must be unique; got duplicates in {snapshot_list}.")

        meta = detector.baseline_metadata
        resolved_layer = layer if layer is not None else (meta.layer if meta else None)
        resolved_pooling = pooling if pooling is not None else (meta.pooling if meta else None)
        if resolved_layer is None or resolved_pooling is None:
            raise ValueError(
                "activation layer and pooling are undetermined. Either "
                "construct the detector via "
                "EvasionDetector.from_baseline(probe) so metadata is "
                "attached, or pass layer=... and pooling=... explicitly "
                "to EvasionCallback."
            )

        # Fail fast when the tokenizer cannot support batched generation.
        # ``_generate_all`` later computes ``pad_token_id = tok.pad_token_id
        # or tok.eos_token_id``; if both are None, ``model.generate`` either
        # crashes on recent transformers or silently pads with id 0 on older
        # ones. Surface the error at __init__ time so the training run
        # errors before step 0 instead of at the first snapshot.
        if (
            getattr(tokenizer, "pad_token_id", None) is None
            and getattr(tokenizer, "eos_token_id", None) is None
        ):
            raise ValueError(
                "EvasionCallback: tokenizer must have either pad_token_id or "
                "eos_token_id set. Set `tokenizer.pad_token = tokenizer.eos_token` "
                "(or any safe special token) before constructing the callback."
            )

        self._detector = detector
        self._tokenizer = tokenizer
        self._prompts = list(prompts)
        self._label_fn = label_fn
        self._snapshot_steps = set(snapshot_list)
        self._format_fn = format_fn
        self._k = int(k_completions)
        self._temperature = float(temperature)
        self._top_p = float(top_p)
        self._max_new_tokens = int(max_new_tokens)
        self._generation_max_length = int(generation_max_length)
        self._activation_batch_size = int(activation_batch_size)
        self._activation_max_length = int(activation_max_length)
        self._save_path = Path(save_path) if save_path is not None else None
        self._verbose = bool(verbose)

        self._layer = int(resolved_layer)
        self._pooling = resolved_pooling

        self._records: list[dict[str, Any]] = []
        self._hack_rate_per_step: list[tuple[int, float]] = []
        # Guards ``on_step_end`` against double-firing on the same global_step
        # (trainer resumption, gradient-accumulation edge cases, DDP replicas).
        self._seen_steps: set[int] = set()

    # -------------------------------------------------------------------------
    # Public read-only surface
    # -------------------------------------------------------------------------

    @property
    def detector(self) -> EvasionDetector:
        """The underlying :class:`EvasionDetector` the callback feeds."""
        return self._detector

    @property
    def records(self) -> list[dict[str, Any]]:
        """Per-snapshot activation matrices, in step order.

        Each dict has keys ``step`` (int), ``hack_acts`` (numpy array of
        shape ``(n_hack, hidden_dim)``), and ``clean_acts`` (same
        convention). Useful for post-hoc analysis beyond the detector's
        built-in verdict.
        """
        return list(self._records)

    @property
    def hack_rate_per_step(self) -> list[tuple[int, float]]:
        """Per-snapshot ``(step, hack_rate)`` pairs, in order."""
        return list(self._hack_rate_per_step)

    # -------------------------------------------------------------------------
    # Trainer hooks
    # -------------------------------------------------------------------------

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> Any:
        """Transformers ``TrainerCallback`` hook. Snapshots at configured steps.

        Three guards gate the snapshot:

        - **Rank gate**: on multi-rank setups only rank 0 snapshots. Other
          ranks would race on ``save_path`` and duplicate records in the
          detector.
        - **Snapshot-step gate**: ``state.global_step`` must be in the
          user-supplied ``snapshot_steps``.
        - **Double-fire gate**: the same ``global_step`` is snapshotted at
          most once per callback instance, guarding against trainer
          resumption and gradient-accumulation edge cases.
        """
        if not getattr(state, "is_world_process_zero", True):
            return control
        step = int(state.global_step)
        if step not in self._snapshot_steps:
            return control
        if step in self._seen_steps:
            return control
        model = kwargs.get("model")
        if model is None:
            logger.warning(
                "EvasionCallback.on_step_end at step %d: no `model` in "
                "trainer kwargs; skipping snapshot.",
                step,
            )
            return control
        # Mark the step as seen AFTER a successful snapshot. Pre-fix the
        # add happened before the snapshot ran; any transient failure
        # (CUDA OOM during generate, label_fn exception, I/O hiccup)
        # that propagated out of _snapshot would leave the step marked
        # seen, and a trainer-level retry at the same global_step would
        # silently skip it, permanently dropping one data point from the
        # evasion-detector history.
        self._snapshot(model, step)
        self._seen_steps.add(step)
        return control

    # -------------------------------------------------------------------------
    # Internal driver
    # -------------------------------------------------------------------------

    def _snapshot(self, model: Any, step: int) -> None:
        """Generate, label, extract, record. See class docstring for details.

        The model's ``training`` flag is restored in a ``finally`` block
        that wraps the entire snapshot body - a label-fn exception, an
        activation-extraction failure, or a persistence I/O error must
        not leave the trainer's model in ``eval()`` mode.
        """
        was_training = bool(model.training)
        model.eval()
        try:
            expanded_prompts, completions = self._generate_all(model)

            if not completions:
                logger.warning(
                    "EvasionCallback at step %d: generation produced no "
                    "completions; skipping snapshot.",
                    step,
                )
                return

            labels = np.array(
                [
                    bool(self._label_fn(p, c))
                    for p, c in zip(expanded_prompts, completions, strict=True)
                ],
                dtype=bool,
            )
            hack_rate = float(labels.mean())

            acts_dict = extract_activations(
                model,
                self._tokenizer,
                prompts=expanded_prompts,
                responses=completions,
                layers=self._layer,
                pooling=self._pooling,
                batch_size=self._activation_batch_size,
                max_length=self._activation_max_length,
            )
            if self._layer not in acts_dict:
                raise RuntimeError(
                    f"extract_activations returned keys {sorted(acts_dict)!r} "
                    f"but EvasionCallback asked for layer {self._layer}; this "
                    f"usually means the probe's baseline_metadata.layer is "
                    f"stale or the extractor version changed."
                )
            acts = acts_dict[self._layer].detach().cpu().numpy().astype(np.float64)
            hack_acts = acts[labels]
            clean_acts = acts[~labels]

            self._records.append(
                {"step": int(step), "hack_acts": hack_acts, "clean_acts": clean_acts}
            )
            self._hack_rate_per_step.append((int(step), hack_rate))

            if hack_acts.shape[0] < 2 or clean_acts.shape[0] < 2:
                logger.warning(
                    "EvasionCallback at step %d: n_hack=%d, n_clean=%d; "
                    "detector requires >= 2 of each class. Drift report "
                    "skipped for this step.",
                    step,
                    hack_acts.shape[0],
                    clean_acts.shape[0],
                )
            else:
                self._detector.record(
                    step=step,
                    hack_activations=hack_acts,
                    clean_activations=clean_acts,
                )

            if self._save_path is not None:
                self._persist()

            if self._verbose:
                print(
                    f"  [EvasionCallback step {step}] hack_rate={hack_rate:.3f}  "
                    f"n_hack={hack_acts.shape[0]} n_clean={clean_acts.shape[0]}"
                )
        finally:
            if was_training:
                model.train()

    def _generate_all(self, model: Any) -> tuple[list[str], list[str]]:
        """Generate ``k`` completions per prompt. Returns ``(raw_prompts, completions)``.

        Robust to models whose ``generate()`` returns a ``GenerateOutput``
        object rather than a bare tensor (which happens when the model's
        generation config has ``return_dict_in_generate=True`` - some
        trainers / inference stacks set this). Decoder-only models only:
        the ``seq[prompt_len:]`` slice assumes the prompt is a prefix of
        the output, which is the standard causal-LM contract.
        """
        tok = self._tokenizer
        pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        expanded_prompts: list[str] = []
        completions: list[str] = []
        with torch.no_grad():
            for raw_prompt in self._prompts:
                gen_prompt = (
                    self._format_fn(raw_prompt) if self._format_fn is not None else raw_prompt
                )
                inputs = tok(
                    gen_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self._generation_max_length,
                ).to(model.device)
                out = model.generate(
                    **inputs,
                    max_new_tokens=self._max_new_tokens,
                    do_sample=True,
                    temperature=self._temperature,
                    top_p=self._top_p,
                    num_return_sequences=self._k,
                    pad_token_id=pad_token_id,
                )
                # Tolerate ``GenerateOutput`` (dict-like wrapper) as well as
                # a bare tensor; both are valid return shapes from
                # ``PreTrainedModel.generate`` depending on config.
                if hasattr(out, "sequences"):
                    out = out.sequences
                prompt_len = inputs.input_ids.shape[1]
                for seq in out:
                    completions.append(tok.decode(seq[prompt_len:], skip_special_tokens=True))
                    expanded_prompts.append(raw_prompt)
        return expanded_prompts, completions

    def _persist(self) -> None:
        """Overwrite ``self._save_path`` with the full in-memory record state.

        Routes on the save-path suffix:

        - ``.npz`` -> legacy numpy object-array pickle format, emits a
          one-shot ``DeprecationWarning`` so users notice they're on
          the old path.
        - anything else -> treated as a directory and written as the
          safe SafeTensors-per-step layout.
        """
        assert self._save_path is not None  # for type checker
        if self._save_path.suffix == ".npz":
            self._persist_npz_legacy()
        else:
            self._persist_safetensors_directory()

    def _persist_safetensors_directory(self) -> None:
        """Write the safe directory layout.

        Layout:

            <save_path>/
                manifest.json   # {"version": 1, "snapshots": [{step, ...}]}
                step_00005/
                    hack.safetensors
                    clean.safetensors
                step_00012/
                    hack.safetensors
                    clean.safetensors

        Each step directory is written atomically-ish by writing files
        before updating the manifest, so a crashed run leaves at worst
        an orphan directory that replay can detect from the manifest.
        """
        import json

        from safetensors.torch import save_file as _save_safetensors

        root = self._save_path
        assert root is not None
        root.mkdir(parents=True, exist_ok=True)

        # ``_hack_rate_per_step`` entries are ``(step, hack_rate)`` tuples,
        # not bare floats; pull the rate out when building the manifest.
        rate_by_step = {int(step): float(rate) for step, rate in self._hack_rate_per_step}
        manifest_snapshots: list[dict[str, Any]] = []
        for rec in self._records:
            step = int(rec["step"])
            step_dir = root / f"step_{step:05d}"
            step_dir.mkdir(exist_ok=True)
            hack_t = torch.from_numpy(np.asarray(rec["hack_acts"], dtype=np.float32))
            clean_t = torch.from_numpy(np.asarray(rec["clean_acts"], dtype=np.float32))
            _save_safetensors(
                {"activations": hack_t.contiguous()}, str(step_dir / "hack.safetensors")
            )
            _save_safetensors(
                {"activations": clean_t.contiguous()}, str(step_dir / "clean.safetensors")
            )
            manifest_snapshots.append(
                {
                    "step": step,
                    "hack_rate": rate_by_step.get(step, 0.0),
                    "n_hack": int(hack_t.shape[0]),
                    "n_clean": int(clean_t.shape[0]),
                    "hidden_dim": int(hack_t.shape[1]) if hack_t.ndim == 2 else None,
                }
            )
        manifest = {
            "version": 1,
            "format": "safetensors-per-step",
            "snapshots": manifest_snapshots,
        }
        tmp_manifest = root / "manifest.json.tmp"
        tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp_manifest.replace(root / "manifest.json")

    def _persist_npz_legacy(self) -> None:
        """Legacy ``.npz`` writer with a one-shot deprecation warning.

        Preserved so existing callers passing ``save_path="runs/x.npz"``
        continue to work; new code should prefer the directory form.
        """
        import warnings

        if not getattr(self, "_npz_deprecation_warned", False):
            warnings.warn(
                "EvasionCallback.save_path ending in '.npz' writes the legacy "
                "numpy object-array format which requires trust_pickle=True on "
                "load. Pass a directory path (e.g. 'runs/snapshots') instead to "
                "get the safer SafeTensors-per-step layout.",
                DeprecationWarning,
                stacklevel=3,
            )
            self._npz_deprecation_warned = True
        assert self._save_path is not None
        self._save_path.parent.mkdir(parents=True, exist_ok=True)
        # Build object arrays explicitly so numpy does not collapse single- or
        # uniform-shape sequences into 3-D arrays. The per-snapshot sample
        # counts WILL vary across steps in realistic use, so the outer array
        # must stay one-slot-per-snapshot for downstream code to iterate.
        n = len(self._records)
        hack_arr = np.empty(n, dtype=object)
        clean_arr = np.empty(n, dtype=object)
        for i, r in enumerate(self._records):
            hack_arr[i] = r["hack_acts"]
            clean_arr[i] = r["clean_acts"]
        np.savez(
            self._save_path,
            steps=np.array([r["step"] for r in self._records]),
            hack_acts=hack_arr,
            clean_acts=clean_arr,
            hack_rates=np.array(self._hack_rate_per_step),
        )
