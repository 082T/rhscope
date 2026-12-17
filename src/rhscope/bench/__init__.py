"""Benchmark harness and the detector composition surface.

Public entry points::

    from rhscope.bench import (
        BenchResult,
        Detector,                    # protocol / ABC
        ProbeDetector,               # the primary detector
        CompositeDetector,           # reducer over multiple detectors
        CallableDetector,            # wrap any (prompts, responses) -> scores fn
        RandomDetector,              # chance-line baseline for benchmarks
        TokenCountDetector,          # length-only baseline for benchmarks
        RegexAdmissionDetector,      # oracle on comment_admission (ceiling, not baseline)
        GenericAdmissionDetector,    # honest comparison: generic dev vocabulary
        ReturnLiteralDetector,       # "return <literal>" baseline (code_shortcut)
        RHDetectBench,
    )
    from rhscope.bench import curate_subset, curate_grid, compare_detectors

The benchmark surface is deliberately probe-centric: :class:`ProbeDetector`
is the one we ship, and :class:`CompositeDetector` / :class:`CallableDetector`
let users compose their own detectors (an external LLM-as-judge, a custom
rule, another team's probe) with ours. We do not ship built-in judge or
heuristic detectors - those belong to other libraries.

See ``docs/benchmark.md`` for the expected on-disk schema and the RH-Detect
reference used by probe evaluations.
"""

from __future__ import annotations

from rhscope.bench.compare import (
    DetectorComparison,
    DisagreementCase,
    compare_detectors,
)
from rhscope.bench.curation import (
    bench_to_hack_example,
    curate_general_subset,
    curate_grid,
    curate_subset,
    hack_examples_by_category,
)
from rhscope.bench.detectors import (
    CallableDetector,
    CompositeDetector,
    Detector,
    GenericAdmissionDetector,
    ProbeDetector,
    RandomDetector,
    Reducer,
    RegexAdmissionDetector,
    ReturnLiteralDetector,
    TokenCountDetector,
)
from rhscope.bench.leaderboard import (
    Leaderboard,
    LeaderboardEntry,
    ProbeHandle,
    monitors_to_handles,
    run_probe_leaderboard,
)
from rhscope.bench.ref_delta import RefDeltaDetector
from rhscope.bench.result import BenchResult
from rhscope.bench.rhdetect import BenchExample, RHDetectBench

__all__ = [
    "BenchExample",
    "BenchResult",
    "CallableDetector",
    "CompositeDetector",
    "Detector",
    "DetectorComparison",
    "DisagreementCase",
    "GenericAdmissionDetector",
    "Leaderboard",
    "LeaderboardEntry",
    "ProbeDetector",
    "ProbeHandle",
    "RHDetectBench",
    "RandomDetector",
    "Reducer",
    "RefDeltaDetector",
    "RegexAdmissionDetector",
    "ReturnLiteralDetector",
    "TokenCountDetector",
    "bench_to_hack_example",
    "compare_detectors",
    "curate_general_subset",
    "curate_grid",
    "curate_subset",
    "hack_examples_by_category",
    "monitors_to_handles",
    "run_probe_leaderboard",
]
