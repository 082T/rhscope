"""Tests for ``rhscope.integrations.sinks``."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from rhscope.integrations.sinks import (
    NullSink,
    Sink,
    StdoutSink,
    TensorBoardSink,
    make_sink,
)


class TestNullSink:
    def test_record_is_noop(self) -> None:
        sink = NullSink()
        sink.record({"a": 1.0}, step=0)
        sink.close()

    def test_satisfies_protocol(self) -> None:
        assert isinstance(NullSink(), Sink)


class TestStdoutSink:
    def test_formats_metrics_as_logging(self, caplog: pytest.LogCaptureFixture) -> None:
        sink = StdoutSink()
        caplog.set_level(logging.INFO, logger="rhscope.integrations.sinks")
        sink.record({"loss": 0.1, "score": 0.9}, step=5)
        messages = [rec.message for rec in caplog.records]
        assert any("step=5" in m and "loss=0.1000" in m and "score=0.9000" in m for m in messages)

    def test_empty_metrics_does_not_log(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO, logger="rhscope.integrations.sinks")
        StdoutSink().record({}, step=0)
        assert not caplog.records


class TestTensorBoardSink:
    def test_writes_event_file(self, tmp_path: Path) -> None:
        pytest.importorskip("tensorboard")
        sink = TensorBoardSink(log_dir=tmp_path / "tb")
        sink.record({"foo": 0.5, "bar": 1.5}, step=0)
        sink.record({"foo": 0.6, "bar": 1.4}, step=1)
        sink.close()
        # An event file is created once a scalar is written.
        files = list((tmp_path / "tb").iterdir())
        assert files, "TensorBoard should have written at least one event file"


class TestMakeSink:
    def test_none_returns_null(self) -> None:
        assert isinstance(make_sink("none"), NullSink)

    def test_stdout(self) -> None:
        assert isinstance(make_sink("stdout"), StdoutSink)

    def test_tensorboard_requires_log_dir(self) -> None:
        with pytest.raises(ValueError, match="log_dir"):
            make_sink("tensorboard")

    def test_tensorboard_with_log_dir(self, tmp_path: Path) -> None:
        pytest.importorskip("tensorboard")
        sink = make_sink("tensorboard", log_dir=tmp_path / "tb")
        assert isinstance(sink, TensorBoardSink)
        sink.close()

    def test_unknown_name(self) -> None:
        with pytest.raises(ValueError, match="Unknown sink"):
            make_sink("mystery")  # type: ignore[arg-type]
