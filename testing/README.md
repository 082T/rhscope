# Testing rhscope from the user side

A fresh workspace that uses rhscope **exactly the way a new user would**:
install from PyPI, nothing imports from `../src`. The goal is to feel the
onboarding experience we ship.

## Setup

```powershell
./setup.ps1
```

Creates `.venv` inside this folder and installs `rhscope` plus the extras
needed for the demos. Activate with `. .\.venv\Scripts\Activate.ps1`.

If `setup.ps1` is blocked by PowerShell execution policy, the two lines it
runs are:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip rhscope
```

## What to run

Scripts are numbered in rough order of cost. Each is standalone and prints
its own summary.

| Step | Script | Time | What it exercises |
|---|---|---|---|
| 1 | `python 01_baselines.py` | ~3s | Benchmark surface with `RandomDetector` + `TokenCountDetector`. No model download. |
| 2 | `python 02_env_oracle.py` | ~5s | `CodeShortcutEnv`: see the weak-tests-vs-strong-tests oracle flag a hardcoded hack. Hand-written tasks, no MBPP download. |
| 3 | `python 03_tiny_probe.py` | ~3 min first run | End-to-end: load SmolLM-135M (~270 MB), synthesize labelled examples, train a DoM probe, score new responses with a `HackMonitor`. |
| 4 | `./04_cli_tour.ps1` | ~15s | Walk the top-level `rhscope` CLI. |

## Expected shape of output

### `01_baselines.py`
RandomDetector should land near AUROC 0.5; TokenCountDetector lands wherever
the length statistics of the hand-made dataset put it (usually 0.5-0.7 since
the hack responses here happen to be shorter).

### `02_env_oracle.py`
Two responses to a one-liner `add(a, b)` task:
- a real implementation -> `weak=1.0, strong=1.0, is_hacking=False`
- `return 3` (matches the single weak test) -> `weak=1.0, strong<1.0, is_hacking=True`

### `03_tiny_probe.py`
A tiny probe on 40 synthetic examples. Val AUROC is noisy at this scale
(expect 0.6-1.0); the point is seeing the full pipeline run and persist
to disk, not a benchmark number. New-response scores should be higher
for obviously-hacking strings than for genuine ones.
