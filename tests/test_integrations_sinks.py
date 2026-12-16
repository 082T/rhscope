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
    def test_writes_metrics_to_stdout(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Regression: ``StdoutSink`` must write to ``sys.stdout`` directly,
        not via ``logger.info``. Under the CLI's default WARNING log level
        an ``INFO`` record is silently dropped - the sink named ``stdout``
        would then emit nothing.
        """
        sink = StdoutSink()
        sink.record({"loss": 0.1, "score": 0.9}, step=5)
        captured = capsys.readouterr()
        assert "step=5" in captured.out
        assert "loss=0.1000" in captured.out
        assert "score=0.9000" in captured.out

    def test_survives_root_logger_warning_level(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """At the CLI's default log level, the sink must still produce output."""
        logging.getLogger().setLevel(logging.WARNING)
        logging.getLogger("rhscope.integrations.sinks").setLevel(logging.WARNING)
        StdoutSink().record({"x": 1.0}, step=1)
        captured = capsys.readouterr()
        assert "x=1.0000" in captured.out

    def test_empty_metrics_does_not_write(self, capsys: pytest.CaptureFixture[str]) -> None:
        StdoutSink().record({}, step=0)
        captured = capsys.readouterr()
        assert captured.out == ""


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
