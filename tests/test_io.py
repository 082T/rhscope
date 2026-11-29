"""Tests for ``rhscope.io``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rhscope.io import load_probe, save_probe
from rhscope.metadata import ProbeMetadata


class TestSaveProbeRoundtrip:
    def test_bare_stem_writes_both_files(
        self,
        probe_stem: Path,
        sample_tensors: dict[str, torch.Tensor],
        sample_metadata: ProbeMetadata,
    ) -> None:
        safetensors_path, json_path = save_probe(probe_stem, sample_tensors, sample_metadata)
        assert safetensors_path.is_file()
        assert json_path.is_file()
        assert safetensors_path.suffix == ".safetensors"
        assert json_path.suffix == ".json"
        assert safetensors_path.with_suffix("") == json_path.with_suffix("")

    def test_round_trip_tensors_bitwise_equal(
        self,
        probe_stem: Path,
        sample_tensors: dict[str, torch.Tensor],
        sample_metadata: ProbeMetadata,
    ) -> None:
        save_probe(probe_stem, sample_tensors, sample_metadata)
        loaded_tensors, _ = load_probe(probe_stem)
        assert set(loaded_tensors) == set(sample_tensors)
        for name, tensor in sample_tensors.items():
            assert torch.equal(loaded_tensors[name], tensor.detach().cpu())

    def test_round_trip_metadata_equal(
        self,
        probe_stem: Path,
        sample_tensors: dict[str, torch.Tensor],
        sample_metadata: ProbeMetadata,
    ) -> None:
        save_probe(probe_stem, sample_tensors, sample_metadata)
        _, loaded_metadata = load_probe(probe_stem)
        assert loaded_metadata == sample_metadata

    def test_accepts_safetensors_suffix_stem(
        self,
        probe_stem: Path,
        sample_tensors: dict[str, torch.Tensor],
        sample_metadata: ProbeMetadata,
    ) -> None:
        stem_with_suffix = probe_stem.with_suffix(".safetensors")
        save_probe(stem_with_suffix, sample_tensors, sample_metadata)
        loaded_tensors, loaded_metadata = load_probe(stem_with_suffix)
        assert loaded_metadata == sample_metadata
        assert torch.equal(loaded_tensors["direction"], sample_tensors["direction"])

    def test_accepts_json_suffix_stem_on_load(
        self,
        probe_stem: Path,
        sample_tensors: dict[str, torch.Tensor],
        sample_metadata: ProbeMetadata,
    ) -> None:
        save_probe(probe_stem, sample_tensors, sample_metadata)
        json_stem = probe_stem.with_suffix(".json")
        loaded_tensors, loaded_metadata = load_probe(json_stem)
        assert loaded_metadata == sample_metadata
        assert torch.equal(loaded_tensors["direction"], sample_tensors["direction"])

    def test_creates_missing_parent_directory(
        self,
        tmp_path: Path,
        sample_tensors: dict[str, torch.Tensor],
        sample_metadata: ProbeMetadata,
    ) -> None:
        nested_stem = tmp_path / "a" / "b" / "c" / "probe"
        assert not nested_stem.parent.exists()
        save_probe(nested_stem, sample_tensors, sample_metadata)
        assert nested_stem.with_suffix(".safetensors").is_file()
        assert nested_stem.with_suffix(".json").is_file()

    def test_moves_gpu_tensors_to_cpu(
        self,
        probe_stem: Path,
        sample_metadata: ProbeMetadata,
    ) -> None:
        tensors = {"x": torch.randn(4)}
        save_probe(probe_stem, tensors, sample_metadata)
        loaded, _ = load_probe(probe_stem)
        assert loaded["x"].device.type == "cpu"


class TestSaveProbeErrors:
    def test_empty_tensors_dict_raises(
        self,
        probe_stem: Path,
        sample_metadata: ProbeMetadata,
    ) -> None:
        with pytest.raises(ValueError, match="empty tensor dict"):
            save_probe(probe_stem, {}, sample_metadata)


class TestLoadProbeErrors:
    def test_missing_safetensors_raises(
        self,
        tmp_path: Path,
        sample_metadata: ProbeMetadata,
    ) -> None:
        json_only_stem = tmp_path / "orphan"
        json_only_stem.with_suffix(".json").write_text(
            sample_metadata.model_dump_json(), encoding="utf-8"
        )
        with pytest.raises(FileNotFoundError, match="tensors"):
            load_probe(json_only_stem)

    def test_missing_json_raises(
        self,
        tmp_path: Path,
        sample_tensors: dict[str, torch.Tensor],
    ) -> None:
        from safetensors.torch import save_file

        tensors_only_stem = tmp_path / "orphan"
        save_file(sample_tensors, str(tensors_only_stem.with_suffix(".safetensors")))
        with pytest.raises(FileNotFoundError, match="metadata"):
            load_probe(tensors_only_stem)
