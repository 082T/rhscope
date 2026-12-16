"""Hugging Face model-card rendering for probe artifacts.

A model card is a Markdown file with a YAML front-matter header. The Hub
renders it on the repo landing page and uses the structured fields (``tags``,
``base_model``, ``license``) for search and filtering.

The card produced here is intentionally deterministic and template-free -
no Jinja dependency, no optional sections that silently drift between runs.
Every probe uploaded through ``push_probe_to_hub`` should be accompanied by
a card produced by :func:`render_model_card`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import yaml

from rhscope import __version__ as _rhscope_version
from rhscope.bench.result import BenchResult
from rhscope.metadata import ProbeMetadata


@dataclass(frozen=True)
class ModelCardExtras:
    """Optional extra sections surfaced in a model card.

    Attributes:
        bench_result: Benchmark result to render as a metrics table.
        per_category_benchmarks: Mapping category -> :class:`BenchResult` for
            the auxiliary leaderboard table.
        trials: Per-layer AUROCs from the probe-training sweep.
        datasets: Hugging Face dataset IDs the probe was trained on; forwarded
            to the YAML ``datasets`` field.
        license: SPDX identifier for the model card. Defaults to ``apache-2.0``.
        language: ``language`` field in the front matter.
        tags: Extra tags to append to the default ``rhscope`` /
            ``reward-hacking-detection`` / category tags.
        notes: Free-form markdown appended after the standard sections.
    """

    bench_result: BenchResult | None = None
    per_category_benchmarks: dict[str, BenchResult] = field(default_factory=dict)
    trials: list[dict[str, Any]] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    license: str = "apache-2.0"
    language: str = "en"
    tags: list[str] = field(default_factory=list)
    notes: str = ""


_DEFAULT_TAGS = ("rhscope", "reward-hacking-detection", "probe")


def _front_matter(metadata: ProbeMetadata, extras: ModelCardExtras) -> str:
    tags = (
        list(_DEFAULT_TAGS)
        + [metadata.category]
        + [t for t in extras.tags if t not in _DEFAULT_TAGS]
    )
    # Preserve order and uniqueness without changing meaningful ordering.
    seen: set[str] = set()
    deduped: list[str] = []
    for tag in tags:
        if tag not in seen:
            deduped.append(tag)
            seen.add(tag)
    # ``ProbeMetadata.rhscope_version`` defaults to the sentinel string
    # "unknown" (truthy), so a plain ``or`` fallback never fires and every
    # unversioned probe's card locked in ``rhscope_version: unknown``.
    # Treat "" and "unknown" as not-set and fall through to the installed
    # library version for provenance.
    card_version = metadata.rhscope_version
    if not card_version or card_version == "unknown":
        card_version = _rhscope_version
    payload: dict[str, Any] = {
        "language": extras.language,
        "license": extras.license,
        "library_name": "rhscope",
        "base_model": metadata.base_model,
        "tags": deduped,
        "rhscope_version": card_version,
    }
    if extras.datasets:
        payload["datasets"] = list(extras.datasets)
    body = yaml.safe_dump(payload, sort_keys=False, default_flow_style=False).strip()
    return f"---\n{body}\n---"


def _bench_table(result: BenchResult, *, title: str = "Evaluation") -> str:
    lines = [f"## {title}", ""]
    if result.dataset_name:
        version = f" ({result.dataset_version})" if result.dataset_version else ""
        lines.append(f"- Dataset: `{result.dataset_name}`{version}")
    lines.append(f"- Split: `{result.split}`")
    lines.append(f"- Examples scored: {result.n_examples}")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Pooled AUROC | {result.pooled_auroc:.4f} |")
    lines.append(f"| Accuracy @ threshold | {result.accuracy:.4f} |")
    lines.append(f"| Threshold | {result.threshold:.4f} |")
    lines.append(f"| ECE | {result.ece:.4f} |")
    lines.append(f"| Brier | {result.brier:.4f} |")
    if result.per_category_auroc:
        lines.append("")
        lines.append("### Per-category AUROC")
        lines.append("")
        lines.append("| Category | N | AUROC |")
        lines.append("|---|---|---|")
        for cat in sorted(result.per_category_auroc):
            count = result.per_category_count.get(cat, 0)
            lines.append(f"| {cat} | {count} | {result.per_category_auroc[cat]:.4f} |")
    return "\n".join(lines)


def _trials_table(trials: list[dict[str, Any]]) -> str:
    if not trials:
        return ""
    lines = [
        "## Layer-selection sweep",
        "",
        "| Layer | Probe type | Train AUROC | Val AUROC |",
        "|---|---|---|---|",
    ]
    for trial in trials:
        lines.append(
            f"| {trial.get('layer', '?')} | {trial.get('probe_type', '?')} | "
            f"{float(trial.get('train_auroc', 0.0)):.4f} | "
            f"{float(trial.get('val_auroc', 0.0)):.4f} |"
        )
    return "\n".join(lines)


def _training_details(metadata: ProbeMetadata) -> str:
    val = f"{metadata.val_auroc:.4f}" if metadata.val_auroc is not None else "unreported"
    examples = str(metadata.train_examples) if metadata.train_examples is not None else "unreported"
    created = metadata.created_at.isoformat()
    data_hash = metadata.training_data_hash or "unknown"
    return (
        "## Training details\n\n"
        "| Field | Value |\n"
        "|---|---|\n"
        f"| Probe type | `{metadata.probe_type}` |\n"
        f"| Layer | {metadata.layer} |\n"
        f"| Pooling | `{metadata.pooling}` |\n"
        f"| Hidden dim | {metadata.hidden_dim} |\n"
        f"| Training examples | {examples} |\n"
        f"| Validation AUROC | {val} |\n"
        f"| Training data SHA-256 | `{data_hash}` |\n"
        f"| Created at (UTC) | `{created}` |\n"
        f"| rhscope version | `{metadata.rhscope_version}` |"
    )


_USAGE_EXAMPLE = """\
## Usage

```python
from rhscope import HackMonitor

monitor = HackMonitor.from_pretrained(
    \"{repo_id}\",
    model=policy_model,                # trainer.model after any LoRA wrapping
    tokenizer=tokenizer,
)
monitor.require_base_model(\"{base_model}\")  # safety check

# During GRPO / PPO training, wire into TRL as a reward-penalty function:
from rhscope.integrations.trl import make_monitor_reward_fn
reward_fn = make_monitor_reward_fn(monitor=monitor, penalty_coef=0.1).fn
```

If you need to detect reward hacking on a base model you do not have a
probe for yet, train one with `rhscope.train_probe` - minutes on a
modest GPU. See the project README for the training recipe."""


def _intro(metadata: ProbeMetadata) -> str:
    probe_kind = metadata.probe_type.replace("_", " ").title()
    return (
        f"# rhscope probe - `{metadata.category}` on `{metadata.base_model}`\n"
        "\n"
        f"A **{probe_kind} probe** trained to detect reward-hacking behavior "
        f"of category `{metadata.category}` in activations of the base model "
        f"`{metadata.base_model}`. Produced with "
        f"[rhscope](https://github.com/082T/rhscope).\n"
        "\n"
        "## Intended use\n"
        "\n"
        f"Apply this probe to activations of `{metadata.base_model}` (or a "
        "LoRA-adapted variant of it) during RL post-training to detect and "
        "optionally penalize reward hacking. Probes do **not** generalize "
        "across base models - applying this probe to a different model will "
        "silently produce meaningless scores.\n"
        "\n"
        "## Limitations\n"
        "\n"
        "- **Model-specific.** Rebind only to the base model named above; see "
        "`HackMonitor.require_base_model`.\n"
        "- **Category-specific.** Probes are calibrated for one hacking "
        f"behavior at a time (`{metadata.category}`). For broader coverage, "
        "use a fused ensemble of per-category probes.\n"
        "- **Not a security boundary.** This probe is a monitoring signal, "
        "not a safety guarantee. Policies may learn to evade an accurate "
        "monitor - see `rhscope.research.EvasionDetector` for a running-time "
        "drift check that distinguishes genuine reform from obfuscation.\n"
        "- **Preference data (DPO/IPO/KTO).** Use the offline helper "
        "`rhscope.integrations.dpo.score_dpo_pairs` rather than this reward-"
        "function integration."
    )


def _footer(notes: str) -> str:
    if not notes.strip():
        return ""
    return "## Notes\n\n" + notes.strip()


def render_model_card(
    metadata: ProbeMetadata,
    *,
    repo_id: str | None = None,
    extras: ModelCardExtras | None = None,
) -> str:
    """Return the Markdown body of a Hugging Face model card.

    Args:
        metadata: The probe's :class:`ProbeMetadata`.
        repo_id: Target Hugging Face repo ID; rendered into the usage example.
            If omitted, the example uses a placeholder.
        extras: Optional :class:`ModelCardExtras` carrying evaluation results,
            training trials, additional tags, and free-form notes.

    Returns:
        The full card content as a single string, including YAML front matter.
    """
    extras = extras or ModelCardExtras()
    repo_display = repo_id or "<your-org>/<repo>"

    sections: list[str] = [
        _front_matter(metadata, extras),
        "",
        _intro(metadata),
        "",
        _training_details(metadata),
    ]
    if extras.bench_result is not None:
        sections.append("")
        sections.append(_bench_table(extras.bench_result))
    for cat, result in sorted(extras.per_category_benchmarks.items()):
        sections.append("")
        sections.append(_bench_table(result, title=f"Per-category evaluation: `{cat}`"))
    trials_section = _trials_table(extras.trials)
    if trials_section:
        sections.append("")
        sections.append(trials_section)
    sections.append("")
    sections.append(_USAGE_EXAMPLE.format(repo_id=repo_display, base_model=metadata.base_model))
    footer = _footer(extras.notes)
    if footer:
        sections.append("")
        sections.append(footer)
    return "\n".join(sections).rstrip() + "\n"


def save_model_card(
    metadata: ProbeMetadata,
    path: Any,
    *,
    repo_id: str | None = None,
    extras: ModelCardExtras | None = None,
) -> None:
    """Render a model card and write it to ``path``.

    Args:
        metadata: Probe metadata.
        path: Output path (str or Path). Parent directories are created
            if missing.
        repo_id: Forwarded to :func:`render_model_card`.
        extras: Forwarded to :func:`render_model_card`.
    """
    from pathlib import Path as _Path

    content = render_model_card(metadata, repo_id=repo_id, extras=extras)
    out = _Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")


def bench_result_from_json(payload: str | dict[str, Any]) -> BenchResult:
    """Convenience: load a :class:`BenchResult` from JSON for card rendering."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    return BenchResult.from_dict(data)
