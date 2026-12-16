"""Metric sinks.

A :class:`Sink` is a minimal protocol for writing ``{name: scalar}`` metrics
during training. The integrations module uses sinks to record monitor scores
alongside TRL's built-in logging.

Concrete sinks:

    - :class:`StdoutSink` - log-level-controlled stdout printing.
    - :class:`TensorBoardSink` - ``torch.utils.tensorboard.SummaryWriter``.
    - :class:`WandbSink` - W&B client, optional extra.

Users typically construct sinks via :func:`make_sink` which takes a string
name (``"stdout"`` / ``"tensorboard"`` / ``"wandb"`` / ``"none"``) and
returns an appropriate instance.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

SinkName = Literal["stdout", "tensorboard", "wandb", "none"]


@runtime_checkable
class Sink(Protocol):
    """Minimal metric-sink protocol.

    Implementations must accept any dict of string keys to numeric values
    and a monotonically-increasing step counter. ``close`` is called at the
    end of training so sinks can flush and release handles.
    """

    def record(self, metrics: dict[str, float], step: int) -> None:
        """Write ``metrics`` at the given global step."""

    def close(self) -> None:
        """Release any resources held by the sink."""


class NullSink:
    """No-op sink. Useful as a default when logging is disabled."""

    def record(self, metrics: dict[str, float], step: int) -> None:
        """Discard metrics; included to satisfy the :class:`Sink` protocol."""
        return

    def close(self) -> None:
        """No-op; no resources are held."""
        return


class StdoutSink:
    """Sink that formats metrics as a single-line stdout record per call.

    Formatted as ``[step=N] key1=val1 key2=val2 ...`` so the output remains
    greppable without any JSON framing. Writes directly to ``sys.stdout``
    rather than via a module logger: the CLI's default log level is
    WARNING, which would silently drop every INFO-level record and
    defeat the whole point of a sink named "stdout".
    """

    def __init__(self, *, prefix: str = "rhscope-monitor") -> None:
        self._prefix = prefix

    def record(self, metrics: dict[str, float], step: int) -> None:
        """Emit metrics directly to stdout (not via logging)."""
        if not metrics:
            return
        rendered = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
        sys.stdout.write(f"[{self._prefix} step={step}] {rendered}\n")
        sys.stdout.flush()

    def close(self) -> None:
        """No-op; stdout is not owned by this sink."""
        return


class TensorBoardSink:
    """Sink backed by ``torch.utils.tensorboard.SummaryWriter``.

    Args:
        log_dir: Directory for the TensorBoard event file. Created if
            missing.
        comment: Optional comment appended to the run name.

    The ``tensorboard`` optional extra provides the package used for live
    viewing (``tensorboard``); writing itself only depends on torch.
    """

    def __init__(self, log_dir: str | Path, *, comment: str = "") -> None:
        # Mirror ``WandbSink``'s pattern so a missing tensorboard install
        # produces the actionable ``MissingDependencyError`` instead of the
        # raw ``ImportError: TensorBoard logging requires ...`` that
        # ``torch.utils.tensorboard`` surfaces when the pip package is
        # absent.
        from rhscope._deps import MissingDependencyError

        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise MissingDependencyError(
                "rhscope's TensorBoard metric sink requires the `tensorboard` "
                'package. Install with: pip install "rhscope[tensorboard]"'
            ) from e

        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        self._writer: Any = SummaryWriter(log_dir=str(path), comment=comment)

    def record(self, metrics: dict[str, float], step: int) -> None:
        """Write each metric as a scalar to the TensorBoard event file."""
        for name, value in metrics.items():
            self._writer.add_scalar(name, value, step)

    def close(self) -> None:
        """Flush pending writes and close the underlying ``SummaryWriter``."""
        self._writer.flush()
        self._writer.close()


class WandbSink:
    """Sink backed by the Weights & Biases client.

    Uses an *existing* W&B run if one is active (``wandb.run`` is not
    ``None``) so the trainer and the monitor write to the same run. If no
    run is active, this sink does not start one on its own - call
    ``wandb.init(...)`` yourself first.
    """

    def __init__(self) -> None:
        from rhscope._deps import require

        self._wandb = require("wandb", feature="W&B metric sink")

    def record(self, metrics: dict[str, float], step: int) -> None:
        """Forward ``metrics`` to the active W&B run (no-op if none is active)."""
        if self._wandb.run is None:
            logger.debug("WandbSink: no active wandb.run; skipping record (step=%d).", step)
            return
        self._wandb.log(metrics, step=step)

    def close(self) -> None:
        """No-op; the W&B run's own lifecycle is managed by the caller."""
        return


def make_sink(
    name: SinkName,
    *,
    log_dir: str | Path | None = None,
) -> Sink:
    """Construct a sink by name.

    Args:
        name: Which backend to use. ``"none"`` returns a no-op sink.
        log_dir: Required for ``"tensorboard"`` - the directory for event
            files. Ignored otherwise.

    Returns:
        A :class:`Sink` instance.

    Raises:
        ValueError: If ``name`` is unknown, or if ``log_dir`` is required but
            not supplied.
    """
    if name == "none":
        return NullSink()
    if name == "stdout":
        return StdoutSink()
    if name == "tensorboard":
        if log_dir is None:
            raise ValueError("TensorBoardSink requires log_dir.")
        return TensorBoardSink(log_dir=log_dir)
    if name == "wandb":
        return WandbSink()
    raise ValueError(f"Unknown sink name {name!r}.")
