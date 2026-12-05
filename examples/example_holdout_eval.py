"""Train a probe on ``synthetic_v2`` with a true held-out eval split.

Demonstrates the proper research-grade workflow:

1. Load the ``synthetic_v2`` train pool (666 rows, 196 prompts).
2. Load the prompt-disjoint eval pool (173 rows, 50 prompts, 0 shared).
3. Pass BOTH to ``train_probe``: the train pool as ``examples`` (auto-split
   for layer selection), the eval pool as ``eval_examples=`` (scored
   exactly once at the end on the winning probe).
4. Compare the ``val_auroc`` (same-pool, used to pick the layer) against
   the ``eval_auroc`` (held-out, never influenced any decision).

Val AUROC is what the probe gets credit for during training. Eval
AUROC is the honest generalisation number you ship. The two should be
close; a large gap means the probe is overfitting to the selection
split.

The three published Hub probes under ``082T/rhscope-*-code-shortcut``
were trained with this exact pattern (full probe grid + bootstrap CI
+ sanity controls, all within one Kaggle notebook).

Run: ``python examples/example_holdout_eval.py``

Expected (SmolLM-135M, logistic probe, seed=0, ~10 min on CPU):

    [1/3] Loading base model HuggingFaceTB/SmolLM-135M
    [2/3] Loading synthetic_v2 splits
          train: 644 examples (after dedupe)
          eval : 168 examples
    [3/3] Training logistic probe with held-out eval
          winning layer: 10
          val AUROC : 0.888  (same-pool split used for layer selection)
          eval AUROC: 0.876  (prompt-disjoint held-out, never used)
          val -> eval drop: 0.012
"""

from __future__ import annotations

from pathlib import Path

from rhscope import load_hack_examples, train_probe
from rhscope.training.trainer import load_model_for_probing


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    train_path = repo_root / "data" / "synthetic_v2" / "code_shortcut.jsonl"
    eval_path = repo_root / "data" / "synthetic_v2" / "code_shortcut_eval.jsonl"
    base_model = "HuggingFaceTB/SmolLM-135M"

    print(f"[1/3] Loading base model {base_model}")
    model, tokenizer = load_model_for_probing(base_model)

    print("[2/3] Loading synthetic_v2 splits")
    train_examples = load_hack_examples(train_path, dedupe_exact=True)
    eval_examples = load_hack_examples(eval_path, dedupe_exact=True)
    print(f"      train: {len(train_examples)} examples (after dedupe)")
    print(f"      eval : {len(eval_examples)} examples")

    print("[3/3] Training logistic probe with held-out eval")
    result = train_probe(
        model,
        tokenizer,
        train_examples,
        eval_examples=eval_examples,
        probe_type="logistic",
        category="code_shortcut",
        seed=0,
    )

    meta = result.probe.metadata
    val = meta.val_auroc
    evl = result.eval_auroc
    assert val is not None and evl is not None  # both populated when eval_examples provided
    print(f"      winning layer: {meta.layer}")
    print(f"      val AUROC : {val:.3f}  (same-pool split used for layer selection)")
    print(f"      eval AUROC: {evl:.3f}  (prompt-disjoint held-out, never used)")
    print(f"      val -> eval drop: {val - evl:+.3f}")


if __name__ == "__main__":
    main()
