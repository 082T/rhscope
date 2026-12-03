# Calibrating EvasionDetector thresholds

`EvasionDetector` ships with three library-default thresholds
(`angle_threshold_deg=30`, `collapse_threshold=0.7`, `gap_threshold=0.1`)
chosen to be reasonable starting points. They are **not empirically
derived** - they are deliberate heuristics documented as such in the
module docstring, and the detector emits a one-shot WARNING when a
strong-label verdict is computed against them to discourage uncritical
use.

The *correct* workflow is to calibrate against a short reference pass
on your own policy, where no probe-penalty is applied (so the policy
has no incentive to evade). The calibrated thresholds then reflect
the noise floor of your particular setup - different base models,
different probe hidden-dims, and different eval batch sizes all shift
the noise distribution.

## The calibration recipe

```python
from rhscope.research import EvasionDetector, suggest_thresholds

# 1. Fit a baseline probe on your labelled hack/clean data as usual.
baseline_probe = ...  # e.g. train_probe(...).probe

# 2. During a *reference* run (penalty_coef=0.0, no monitor pressure),
#    record one DriftReport per eval step with fresh hack/clean
#    activations from the running policy.
reference_detector = EvasionDetector(
    baseline_direction=baseline_probe.direction,
    baseline_metadata=baseline_probe.metadata,
)
for step, (hack_acts, clean_acts) in enumerate(reference_eval_loop()):
    reference_detector.record(
        step=step,
        hack_activations=hack_acts,
        clean_activations=clean_acts,
    )

# 3. Derive thresholds from the reference trajectory. suggest_thresholds
#    picks the most-anomalous observed value for each threshold, adds a
#    small safety margin, and floors against library sanity constants
#    (COLLAPSE_FLOOR=0.5, GAP_FLOOR=0.05) so a lucky reference run
#    cannot calibrate you into firing below random.
suggestion = suggest_thresholds(reference_detector.history)
print(suggestion.rationale)

# 4. Use the calibrated thresholds for the real monitored run.
real_detector = EvasionDetector.from_calibration(
    baseline_direction=baseline_probe.direction,
    baseline_metadata=baseline_probe.metadata,
    suggestion=suggestion,
)
```

## Reference calibration artifact

[`artifacts/evasion_calibration_v1.json`](../../artifacts/evasion_calibration_v1.json)
is the output of running `scripts/evasion_calibration.py` against a
synthetic class-separable reference distribution (no policy drift).
It ships three things:

1. **`suggested_thresholds`** - the calibration result for the synthetic
   reference. On this low-noise distribution the suggestion is roughly
   `angle_threshold_deg ≈ 41°`, `collapse_threshold ≈ 0.85`,
   `gap_threshold ≈ 0.06` - tighter than the library defaults
   because the reference has very little noise.
2. **`reference_drift_reports`** - the 15 `DriftReport` dicts the
   suggestion was derived from, for inspection or re-calibration with
   different safety margins.
3. **`methodology`** - the exact procedure used, so a reader can
   reproduce the shipped thresholds or adapt the recipe to their own
   policy.

**The shipped thresholds are a template, not a universal default.**
Real policies have higher reference-noise than the synthetic
distribution, and you should expect `suggest_thresholds` to produce
wider angles and more permissive gap thresholds on real data. The
artifact exists so a user can see what the output structure looks
like without first having to run a real policy through the recipe.

## When to re-calibrate

- Your base model changed (tokenizer upgrade, revision pin, LoRA merge).
- Your probe's hidden-dim changed or the probe type changed.
- Your eval batch size shrank significantly (small-batch angle variance
  is larger; thresholds derived for `n>=50` tighten below the floor
  when fed `n<10` reference reports).
- You are investigating a new category of hacking behaviour whose
  reference-pass drift signature you have not seen before.

## Related

- [`EvasionDetector` module](../../src/rhscope/research/evasion/detector.py)
- [`suggest_thresholds`](../../src/rhscope/research/evasion/thresholds.py)
- [`docs/research/evasion_demo.md`](evasion_demo.md) - end-to-end GRPO
  walkthrough using a user-calibrated threshold on a 1.5B policy.
