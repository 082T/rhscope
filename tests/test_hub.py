"""Tests for ``rhscope.hub``.

The real Hugging Face Hub is never contacted. We monkeypatch
``hf_hub_download`` to return paths from a temporary directory, verifying
that :func:`resolve_probe_stem` and :func:`read_hub_metadata` wire the Hub
call surface correctly.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rhscope import DoMProbe, ProbeMetadata
from rhscope.hub import (
    PROBE_METADATA_FILENAME,
    PROBE_SAFETENSORS_FILENAME,
    _is_local_stem,
    read_hub_metadata,
    resolve_probe_stem,
)


def _trained_probe() -> DoMProbe:
    meta = ProbeMetadata(
        base_model="fake/model",
        layer=4,
        pooling="last_token",
        probe_type="dom",
        category="general",
        hidden_dim=8,
    )
    probe = DoMProbe(meta)
    torch.manual_seed(0)
    hack = torch.randn(16, 8) + 2.0
    clean = torch.randn(16, 8) - 2.0
    probe.fit(hack, clean)
    return probe


class TestIsLocalStem:
    def test_bare_stem_with_safetensors_sibling(self, tmp_path: Path) -> None:
        stem = tmp_path / "foo"
        stem.with_suffix(".safetensors").write_bytes(b"\x00")
        assert _is_local_stem(stem) is True

    def test_safetensors_suffix(self, tmp_path: Path) -> None:
        stem = tmp_path / "foo"
        stem.with_suffix(".safetensors").write_bytes(b"\x00")
        assert _is_local_stem(stem.with_suffix(".safetensors")) is True

    def test_no_file(self, tmp_path: Path) -> None:
        assert _is_local_stem(tmp_path / "nope") is False

    def test_hub_id_without_local_file(self) -> None:
        assert _is_local_stem("your-org/your-probe") is False


class TestResolveProbeStem:
    def test_local_stem_returned_as_is(self, tmp_path: Path) -> None:
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)
        resolved = resolve_probe_stem(stem)
        assert resolved == stem

    def test_safetensors_suffix_is_stripped(self, tmp_path: Path) -> None:
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)
        resolved = resolve_probe_stem(stem.with_suffix(".safetensors"))
        assert resolved == stem

    def test_hub_id_downloads_via_hf_hub(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Write a real probe to a staging dir; the monkeypatched downloader
        # returns these paths when asked.
        staging = tmp_path / "staging"
        staging.mkdir()
        probe = _trained_probe()
        probe.save(staging / "probe")

        def _fake_download(*, repo_id: str, filename: str, revision=None, cache_dir=None) -> str:
            assert repo_id == "rhscope/test-probe"
            if filename == PROBE_SAFETENSORS_FILENAME:
                return str(staging / "probe.safetensors")
            if filename == PROBE_METADATA_FILENAME:
                return str(staging / "probe.json")
            raise AssertionError(f"Unexpected filename {filename!r}.")

        monkeypatch.setattr("rhscope.hub.hf_hub_download", _fake_download, raising=False)
        import rhscope.hub as hub_module

        monkeypatch.setitem(hub_module.__dict__, "hf_hub_download", _fake_download)
        # Also patch the deferred import inside resolve_probe_stem
        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

        resolved = resolve_probe_stem("rhscope/test-probe")
        assert resolved == staging / "probe"

    def test_unknown_source_raises(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def _fail(**_kwargs) -> str:
            raise RuntimeError("404: not found")

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fail)
        with pytest.raises(FileNotFoundError, match="Could not resolve"):
            resolve_probe_stem("not-a-real/repo")


class TestReadHubMetadata:
    def test_local_path(self, tmp_path: Path) -> None:
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)
        meta = read_hub_metadata(stem)
        assert meta.base_model == "fake/model"

    def test_hub_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)

        def _fake_download(*, repo_id: str, filename: str, revision=None) -> str:
            assert filename == PROBE_METADATA_FILENAME
            return str(stem.with_suffix(".json"))

        import huggingface_hub

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
        meta = read_hub_metadata("rhscope/test-probe")
        assert meta.base_model == "fake/model"


class TestPushProbeOrphanCleanup:
    """``push_probe_to_hub`` must clean up repos it created when the upload
    fails, and must never delete repos the user already had.
    """

    def _common_setup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_existed: bool
    ):
        probe = _trained_probe()
        stem = tmp_path / "probe"
        probe.save(stem)

        calls: dict[str, list[tuple]] = {
            "create_repo": [],
            "delete_repo": [],
            "create_commit": [],
        }

        import huggingface_hub

        class _FakeApi:
            def __init__(self, token=None):
                self._token = token

            def whoami(self):
                return {"name": "fake-user"}

            def repo_exists(self, *, repo_id, token=None):
                return repo_existed

            def create_commit(self, *, repo_id, operations, commit_message):
                calls["create_commit"].append((repo_id, len(operations)))
                raise RuntimeError("upload failed mid-flight")

            def delete_repo(self, *, repo_id, token=None, missing_ok=False):
                calls["delete_repo"].append((repo_id, missing_ok))

        def _fake_create_repo(*, repo_id, private, token, exist_ok):
            calls["create_repo"].append((repo_id, private, exist_ok))

        monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
        monkeypatch.setattr(huggingface_hub, "create_repo", _fake_create_repo)
        return stem, calls

    def test_upload_failure_deletes_newly_created_repo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from rhscope.hub import push_probe_to_hub

        stem, calls = self._common_setup(tmp_path, monkeypatch, repo_existed=False)
        with pytest.raises(RuntimeError, match="upload failed mid-flight"):
            push_probe_to_hub(stem, "fake-user/orphan")

        assert len(calls["create_commit"]) == 1
        assert calls["delete_repo"] == [("fake-user/orphan", True)]

    def test_upload_failure_leaves_preexisting_repo_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from rhscope.hub import push_probe_to_hub

        stem, calls = self._common_setup(tmp_path, monkeypatch, repo_existed=True)
        with pytest.raises(RuntimeError, match="upload failed mid-flight"):
            push_probe_to_hub(stem, "fake-user/preexisting")

        assert len(calls["create_commit"]) == 1
        assert calls["delete_repo"] == []  # user's prior repo untouched
