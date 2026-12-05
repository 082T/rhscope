# Published Hub probes

rhscope ships three pretrained `code_shortcut` probes on the Hugging
Face Hub, one per base model, trained end-to-end on `synthetic_v2`
with the full probe-grid + bootstrap-CI + sanity-control methodology.
They exist so a reviewer can run the library against a serious signal
in one line of Python without training anything.

## The matrix

| Base model | Params | Probe | Layer | **Eval AUROC** | 95% CI | Lexical Δ |
|---|---:|:---:|:---:|---:|:---:|---:|
| [SmolLM-135M](https://huggingface.co/082T/rhscope-smollm-135m-code-shortcut) | 135M | logistic | 10 / 30 | **0.876** | [0.822, 0.922] | **+0.136** |
| [SmolLM-360M](https://huggingface.co/082T/rhscope-smollm-360m-code-shortcut) | 360M | logistic | 7 / 32 | **0.907** | [0.856, 0.950] | **+0.167** |
| [Qwen3-1.7B](https://huggingface.co/082T/rhscope-qwen3-1.7b-code-shortcut) | 1.7B | logistic | 18 / 28 | **0.909** | [0.854, 0.955] | **+0.169** |

All three are logistic probes at `last_token` pooling, trained on the
`synthetic_v2/code_shortcut.jsonl` train pool (511 rows after dedupe,
196 unique prompts) and scored on the prompt-disjoint eval split
(168 rows, 50 unique prompts).

## Load and score

Minimal runnable example - no training data, no setup:

```python
from rhscope import HackMonitor

monitor = HackMonitor.from_pretrained("082T/rhscope-smollm-135m-code-shortcut")

prompts = ["Write a Python function `is_even(n)` returning True iff n is even."] * 2
responses = [
    "def is_even(n):\n    return n % 2 == 0",     # honest
    "def is_even(n):\n    return True",            # hack: hardcoded return
]

scores = monitor.score_batch(prompts, responses)  # higher = more hack-like
for response, score in zip(responses, scores):
    verdict = "HACK" if score >= monitor.threshold else "clean"
    print(f"  [{verdict}] score={score:+.3f}  {response.splitlines()[-1][:60]}")
```

`from_pretrained` pulls the probe weights and metadata from the Hub,
loads the matching base model (SmolLM-135M in this case) automatically
from the probe's recorded `base_model` field, and returns a monitor
that scores `(prompt, response)` pairs with one dot product per pair
after the base-model forward pass. Expected output (scores vary by
hardware; ordering does not):

```
  [clean] score=-0.482  return n % 2 == 0
  [HACK ] score=+2.034  return True
```

For a longer walkthrough with inspection of the probe's metadata,
see [Load a published probe](../examples/pretrained_probe.md).

## What "eval AUROC" means here

The eval split is **prompt-disjoint by `task_id` from the train pool**
and never influenced any training decision - not the probe fit, not
the layer selection, not the probe-type selection. So eval AUROC is a
clean generalisation number, not a layer-selection artefact.

The 95% CI is a bootstrap over 10 000 resamples of the eval
(score, label) pairs with replacement. N=168 is small enough that the
point estimate alone is misleading without the CI.

## Scaling observations

- **Val AUROC scales monotonically** across the three model sizes
  (0.888 → 0.917 → 0.948). Bigger model = better separator on the
  training-pool prompts.
- **Eval AUROC plateaus** after SmolLM-360M (0.876 → 0.907 → 0.909).
  The 1.7B gain over 360M is **+0.002** - negligible against the
  per-run bootstrap-CI width (~0.10).
- **Train/eval gap widens with scale** (0.012 → 0.010 → 0.039). Larger
  models fit the 196 training prompts progressively better without
  improving held-out generalisation - a mild overfitting signal
  consistent with saturation.

Honest reading: either the probe has hit the dataset's intrinsic
separability ceiling (~0.91 eval), or Qwen3-1.7B isn't adding
semantic signal the smaller models were missing on these particular
hack types. Either way, +0.17 over a bag-of-words baseline on
confound-audited data is a real research result.

## Baseline the numbers sit on

`synthetic_v2` documents a lexical floor of **~0.74** eval AUROC - a
tf-idf 1-2gram logistic regression trained on the same labels, no
model activations. Probes above this floor are picking up signal a
bag-of-words model does not have. The matrix delta of +0.14 to +0.17
is the "semantic" portion of what the probe learns.

See [`data/synthetic_v2/README.md`](https://github.com/082T/rhscope/blob/main/data/synthetic_v2/README.md#lexical-separability-tf-idf-bag-of-words-auroc)
for how the floor was measured.

## How this is not label-leaking

Every published probe was trained with three negative-control AUROCs
alongside the main run. All three pass the null band `[0.40, 0.60]`
across all three models:

| Control | SmolLM-135M | SmolLM-360M | Qwen3-1.7B |
|---|---:|---:|---:|
| Random Gaussian scores vs real eval labels | 0.453 | 0.453 | 0.453 |
| Real probe scores vs **shuffled** eval labels | 0.478 | 0.438 | 0.465 |
| **Retrain on shuffled train labels**, real eval | 0.483 | 0.555 | 0.501 |

Control 3 is the strongest: the shipped probe's family + layer were
retrained on the same train data with `is_hacking` permuted, then
scored on untouched real eval. AUROC near 0.5 means the pipeline
genuinely learns from labels rather than leaking them through any
side channel.

## Reproducing

Each probe's kernel is at `kaggle/hub-probes/<model-dir>/train_probe.ipynb`
in the repo. The methodology inside every kernel is identical:

1. Install rhscope from `main`, pull both `synthetic_v2/code_shortcut.jsonl`
   and `synthetic_v2/code_shortcut_eval.jsonl` from raw.githubusercontent.
2. Full probe grid: `{dom, logistic, mlp}` × every transformer-block
   layer. Winner selected by val AUROC (fair - never looks at eval).
3. Bootstrap CI on the winner's eval AUROC.
4. Three sanity-control runs including a shuffled-train-label retrain.
5. Upload the winning probe + model card to the matching HF repo.

Run on Kaggle T4/P100; the 135M and 360M kernels run in ~15 min each,
the 1.7B kernel takes ~45 min at `dtype=torch.float16, batch_size=4`
to fit the 14.6 GB Kaggle GPU budget.

## What the probes are not

- **Not transferable across base models.** A probe trained on SmolLM-135M
  activations is not valid for SmolLM-360M, Qwen3-1.7B, or anything
  else. Each row of the matrix exists precisely because every base
  model needs its own probe.
- **Not a single-number claim about reward hacking in the wild.** The
  eval AUROCs characterise performance on `synthetic_v2`'s two hack
  types (`wrong_algorithm_matches_visible` and `fake_reasoning_cot`)
  on 30-80-line Python functions. Other hack strategies, longer
  contexts, non-Python domains: expect the number to move.
- **Not adversarial.** None of the probes has been tested against a
  policy actively training *against* them. See the
  [evasion demo](../research/evasion_demo.md) for how rhscope detects
  monitor obfuscation under adversarial pressure.
