"""Multi-probe benchmark runner.

Scoring a single probe against a bench is the job of
:meth:`RHDetectBench.evaluate`; running the same bench against *many* probes
- as happens when reporting a probe-grid result - introduces two concerns
that a single-probe runner does not need to solve:

    1. **Model sharing.** Probes trained on the same base model should share
       the loaded model so we do not re-download and re-initialize for every
       probe. Doing so is both slow and would exhaust VRAM on any
       memory-constrained GPU.
    2. **Comparable output.** A reviewer should be able to read a single
       markdown table that ranks probes head-to-head with identical
       benchmark settings.

:class:`Leaderboard` is the result object; :func:`run_probe_leaderboard` is
the driver.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rhscope.bench.detectors import ProbeDetector
from rhscope.bench.result import BenchResult
from rhscope.bench.rhdetect import RHDetectBench
from rhscope.probes.base import Probe

if TYPE_CHECKING:  # Avoid circular import: monitor imports from bench.detectors.
    from rhscope.monitor import HackMonitor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LeaderboardEntry:
    """One probe's evaluation on the shared bench.

    Attributes:
        name: Display name used in the leaderboard table. Usually the
            ``<base_model>/<category>`` slug.
        probe_source: Local stem or Hub ID the probe was loaded from.
        result: The full :class:`BenchResult`.
    """

    name: str
    probe_source: str
    result: BenchResult


@dataclass
class Leaderboard:
    """Collection of :class:`LeaderboardEntry` with rendering helpers.

    Entries are kept in the order they were added; :meth:`sorted_by` returns
    a new leaderboard sorted by any numeric field of :class:`BenchResult`.
    """

    entries: list[LeaderboardEntry] = field(default_factory=list)
    dataset_name: str = ""
    dataset_version: str = ""

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, entry: LeaderboardEntry) -> None:
        """Append ``entry`` to the leaderboard in place."""
        self.entries.append(entry)

    def sorted_by(
        self,
        key: str = "pooled_auroc",
        *,
        descending: bool = True,
    ) -> Leaderboard:
        """Return a new :class:`Leaderboard` sorted by a numeric result field.

        Args:
            key: Attribute of :class:`BenchResult` to sort on.
            descending: Sort order. Defaults to descending (best first).
        """

        def _extract(entry: LeaderboardEntry) -> float:
            value = getattr(entry.result, key)
            if not isinstance(value, (int, float)):
                raise TypeError(
                    f"Cannot sort leaderboard by {key!r}: values are "
                    f"{type(value).__name__}, not numeric."
                )
            return float(value)

        reordered = sorted(self.entries, key=_extract, reverse=descending)
        return Leaderboard(
            entries=list(reordered),
            dataset_name=self.dataset_name,
            dataset_version=self.dataset_version,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict representation of the leaderboard."""
        return {
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "entries": [
                {
                    "name": e.name,
                    "probe_source": e.probe_source,
                    "result": e.result.to_dict(),
                }
                for e in self.entries
            ],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Return the leaderboard as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save_json(self, path: str | Path, *, indent: int | None = 2) -> Path:
        """Write the leaderboard JSON to ``path`` and return the resolved Path."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(indent=indent), encoding="utf-8")
        return out

    def summary(self) -> str:
        """Render the leaderboard as a markdown ranking table."""
        if not self.entries:
            return "_(no probes evaluated)_\n"
        header = "## Leaderboard"
        if self.dataset_name:
            version = f" ({self.dataset_version})" if self.dataset_version else ""
            header += f" - {self.dataset_name}{version}"
        lines = [header, ""]
        lines.append("| Rank | Probe | Source | N | Pooled AUROC | Accuracy | ECE | Brier |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for idx, entry in enumerate(self.entries, start=1):
            r = entry.result
            lines.append(
                f"| {idx} | `{entry.name}` | `{entry.probe_source}` | "
                f"{r.n_examples} | {r.pooled_auroc:.4f} | {r.accuracy:.4f} | "
                f"{r.ece:.4f} | {r.brier:.4f} |"
            )
        return "\n".join(lines) + "\n"

    def save_summary(self, path: str | Path) -> Path:
        """Write the markdown summary to ``path`` and return the resolved Path."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.summary(), encoding="utf-8")
        return out


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------


@dataclass
class ProbeHandle:
    """Pair a probe with the base-model identifier it should be scored on.

    The model identifier is used to batch probes sharing the same base model
    so each model is loaded at most once during a leaderboard run.
    """

    name: str
    probe: Probe
    source: str
    base_model_override: str | None = None

    @property
    def base_model(self) -> str:
        """Effective base-model identifier (override if set, else from metadata)."""
        return self.base_model_override or self.probe.metadata.base_model


ModelLoader = Any  # callable: (model_name_or_path: str) -> (model, tokenizer)


def run_probe_leaderboard(
    probes: Iterable[ProbeHandle],
    bench: RHDetectBench,
    *,
    model_loader: ModelLoader,
    limit: int | None = None,
    batch_size: int = 8,
    max_length: int = 1024,
) -> Leaderboard:
    """Evaluate every probe in ``probes`` against ``bench``.

    Probes sharing the same base model are grouped so the model is loaded
    exactly once per unique base model.

    Args:
        probes: Iterable of :class:`ProbeHandle`.
        bench: The benchmark to evaluate on.
        model_loader: Callable ``(model_name_or_path) -> (model, tokenizer)``.
            Typically :func:`rhscope.training.trainer.load_model_for_probing`;
            the indirection lets tests pass a mock.
        limit: Optional cap on examples per probe.
        batch_size: Mini-batch size for activation extraction.
        max_length: Token truncation length.

    Returns:
        :class:`Leaderboard` with one entry per probe, in input order.
    """
    probe_list = list(probes)
    grouped: dict[str, list[ProbeHandle]] = {}
    for handle in probe_list:
        grouped.setdefault(handle.base_model, []).append(handle)

    board = Leaderboard(
        dataset_name=bench.dataset_name,
        dataset_version=bench.dataset_version,
    )
    for base_model, handles in grouped.items():
        logger.info(
            "Loading base model %s for %d probe(s): %s",
            base_model,
            len(handles),
            [h.name for h in handles],
        )
        model, tokenizer = model_loader(base_model)
        for handle in handles:
            detector = ProbeDetector(
                probe=handle.probe,
                model=model,
                tokenizer=tokenizer,
                batch_size=batch_size,
                max_length=max_length,
            )
            logger.info("Scoring probe %s on %s", handle.name, bench.dataset_name)
            result = bench.evaluate(detector, limit=limit)
            board.add(
                LeaderboardEntry(
                    name=handle.name,
                    probe_source=handle.source,
                    result=result,
                )
            )
    return board


def monitors_to_handles(
    monitors: Mapping[str, HackMonitor],
    *,
    sources: Mapping[str, str] | None = None,
) -> list[ProbeHandle]:
    """Convenience: turn a ``{name: HackMonitor}`` mapping into probe handles.

    Only probe-backed monitors can be turned into leaderboard handles -
    heuristic and judge monitors have no activation-level ``Probe`` to
    pass through. Non-probe monitors raise :class:`TypeError`.

    Args:
        monitors: Named monitors; the key becomes the leaderboard entry name.
        sources: Optional mapping of the same names to source paths (local
            stem or Hub ID) for provenance display. Defaults to ``"local"``.
    """
    from rhscope.monitor import ProbeHackMonitor

    handles: list[ProbeHandle] = []
    for name, monitor in monitors.items():
        if not isinstance(monitor, ProbeHackMonitor):
            raise TypeError(
                f"monitors_to_handles only supports probe-backed monitors; "
                f"{name!r} wraps a model-agnostic detector. Benchmark it "
                f"directly via RHDetectBench.evaluate(monitor.detector)."
            )
        source = (sources or {}).get(name, "local")
        handles.append(ProbeHandle(name=name, probe=monitor.probe, source=source))
    return handles
