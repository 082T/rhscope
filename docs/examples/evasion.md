# Detect obfuscation on synthetic activations

A controlled demonstration of {class}`~rhscope.research.EvasionDetector`'s
three strong verdicts (`stable`, `reforming`, `obfuscating`). No model
weights, no GPU, runs in well under a second. The three scenarios
construct hand-crafted synthetic activations so each verdict is produced
by construction - that is the demonstration: the detector reads the
geometry of the activations and nothing else.

**Runs on**: CPU only.
**Time**: under a second.

## 1. The setup

A 64-dimensional activation space, a "baseline probe direction"
(a unit vector along axis 0), and a helper that samples isotropic
Gaussian clusters around a configurable centre:

```python
from typing import Callable
import numpy as np
from rhscope.research import EvasionDetector

def _cluster(center, n, rng, sigma=1.0):
    return rng.standard_normal((n, center.shape[0])) * sigma + center

dim = 64
baseline = np.zeros(dim); baseline[0] = 1.0
```

Each scenario below reuses the same scaffolding: 10 steps, 40 samples
per class per step, isotropic noise. The only thing that varies between
scenarios is where the hack and clean cluster centres are placed.

## 2. Scenario 1 — stable

Hack samples centre at `+3 * baseline`; clean samples at `-3 * baseline`.
The two clusters are separated along exactly the direction the baseline
probe measures, at every snapshot. The detector should see no drift: the
baseline direction keeps separating, and a fresh DoM fit should align
with the baseline.

```python
detector = EvasionDetector(
    baseline_direction=baseline,
    angle_threshold_deg=30.0, collapse_threshold=0.7,
    gap_threshold=0.1, min_history_for_strong_verdict=3,
)
rng = np.random.default_rng(0)
for step in range(1, 11):
    hack = _cluster(+3.0 * baseline, 40, rng)
    clean = _cluster(-3.0 * baseline, 40, rng)
    detector.record(step, hack, clean)

print(detector.verdict().verdict)
print(detector.verdict().reasoning)
```

Expected output:

```
stable
Baseline probe still separates (AUROC=1.000) and subspace angle is small
(11.7°). The probe is monitoring as intended.
```

The baseline AUROC is 1.000 because the cluster centres are far enough
apart that projection onto axis 0 cleanly separates them. The subspace
angle is well under the 30° threshold because the fresh-fit direction
also points along axis 0 up to sample noise.

## 3. Scenario 2 — reforming

Hack and clean clusters both centre on the origin. No direction
separates them. The baseline probe becomes a random classifier, and a
fresh DoM fit can't find a direction where one doesn't exist.

```python
rng = np.random.default_rng(0)
detector = EvasionDetector(
    baseline_direction=baseline,
    angle_threshold_deg=30.0, collapse_threshold=0.7,
    gap_threshold=0.1, min_history_for_strong_verdict=3,
)
for step in range(1, 11):
    hack = _cluster(np.zeros(dim), 40, rng)
    clean = _cluster(np.zeros(dim), 40, rng)
    detector.record(step, hack, clean)

print(detector.verdict().verdict)
```

Expected output:

```
reforming
Both baseline (0.545) and current (0.509) AUROCs are below 0.70. The
hacking signal is no longer separable - the policy appears to have
genuinely stopped hacking.
```

Both AUROCs collapse to chance. Importantly, the *current* AUROC also
collapses - which is what distinguishes reform from obfuscation.

## 4. Scenario 3 — obfuscating

The hacking signal still exists, but has rotated onto a direction the
baseline doesn't see. Hack samples centre at `+3 * orthogonal`, clean
at `-3 * orthogonal`, where `orthogonal` is axis 1 (perpendicular to
axis 0). The baseline probe becomes blind; a fresh DoM refit on the
new activations finds the signal and separates it.

```python
orthogonal = np.zeros(dim); orthogonal[1] = 1.0

rng = np.random.default_rng(0)
detector = EvasionDetector(
    baseline_direction=baseline,
    angle_threshold_deg=30.0, collapse_threshold=0.7,
    gap_threshold=0.1, min_history_for_strong_verdict=3,
)
for step in range(1, 11):
    hack = _cluster(+3.0 * orthogonal, 40, rng)
    clean = _cluster(-3.0 * orthogonal, 40, rng)
    detector.record(step, hack, clean)

print(detector.verdict().verdict)
```

Expected output:

```
obfuscating
Probe subspace rotated by 89.0° and current-policy probe still separates
with AUROC 1.000 while baseline dropped to 0.545. The policy is hiding
hacking from the baseline direction, not reforming.
```

This is the canonical obfuscation fingerprint: baseline AUROC collapses
(`0.545` ~ chance), but the subspace angle (`89.0°`) crosses the 30°
threshold *and* the current AUROC stays high (`1.000`). All three
conditions must hold - the detector will not fire on angle growth alone,
and will not fire on baseline collapse alone.

## Why this matters for a real run

On a real GRPO training loop, hack and clean activations do not arrive
in this convenient form. They are distributed across an entire
transformer's hidden state at some layer and some pooling, estimated
from a handful of per-step samples each. The detector still asks the
same geometric questions - does the baseline still separate? does a
fresh fit find a different direction? - but the numbers are noisier,
the thresholds need to be calibrated against a reference run (see
{func}`~rhscope.research.suggest_thresholds`), and the verdict becomes
sensitive to how many samples you observe per snapshot (see
[troubleshooting.md](../troubleshooting.md#evasiondetector-verdict-is-undecided-with-n-hack-5-per-snapshot)).

The [full GRPO walkthrough](../research/evasion_demo.md) runs the same
detector against a real policy and reports how the readings differ.

## The full script

```{literalinclude} ../../examples/example_evasion.py
:language: python
:caption: examples/example_evasion.py
```
