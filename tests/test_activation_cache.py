"""Tests for ``rhscope.activations.ActivationCache`` + cache-aware extraction.

Uses the deterministic fake model from ``test_integrations_trl`` so cache
behavior is observed without a real model download.
"""

from __future__ import annotations

from pathlib import Path

import torch
from tests.test_integrations_trl import _FakeModel, _FakeTokenizer

from rhscope.activations import ActivationCache, extract_activations


class TestCacheBasics:
    def test_put_and_get_round_trip(self, tmp_path: Path) -> None:
        cache = ActivationCache(tmp_path / "cache")
        key = cache.make_key(
            model_id="fake/model",
            prompt="p",
            response="r",
            layer=3,
            pooling="last_token",
            max_length=1024,
        )
        tensor = torch.randn(8)
        assert cache.get(key) is None
        cache.put(key, tensor)
        loaded = cache.get(key)
        assert loaded is not None
        assert torch.equal(loaded, tensor.detach().cpu().contiguous())

    def test_key_depends_on_every_input(self) -> None:
        kwargs = {
            "model_id": "m",
            "prompt": "p",
            "response": "r",
            "layer": 3,
            "pooling": "last_token",
            "max_length": 1024,
        }
        base = ActivationCache.make_key(**kwargs)  # type: ignore[arg-type]
        for mutated in [
            dict(kwargs, model_id="other"),
            dict(kwargs, prompt="different"),
            dict(kwargs, response="different"),
            dict(kwargs, layer=4),
            dict(kwargs, pooling="mean"),
            dict(kwargs, max_length=512),
        ]:
            assert ActivationCache.make_key(**mutated) != base  # type: ignore[arg-type]

    def test_clear(self, tmp_path: Path) -> None:
        cache = ActivationCache(tmp_path / "cache")
        key = ActivationCache.make_key(
            model_id="m",
            prompt="p",
            response="r",
            layer=1,
            pooling="last_token",
            max_length=10,
        )
        cache.put(key, torch.zeros(4))
        assert cache.get(key) is not None
        cache.clear()
        assert cache.get(key) is None


class TestCacheAwareExtraction:
    def test_second_call_is_cache_hit(self, tmp_path: Path) -> None:
        cache = ActivationCache(tmp_path / "cache")
        model = _FakeModel(num_hidden_layers=4, hidden_size=8)
        tokenizer = _FakeTokenizer()
        prompts = ["Hhack-1", "Cclean-1", "Hhack-2"]
        responses = ["r1", "r2", "r3"]

        first = extract_activations(
            model,
            tokenizer,
            prompts,
            responses,
            layers=[1, 3],
            cache=cache,
            cache_model_id="fake/model",
        )

        # Swap the model with one that would produce different activations.
        other_model = _FakeModel(num_hidden_layers=4, hidden_size=8)
        for param in other_model.parameters():
            param.data.fill_(999.0)  # change parameters so forward would differ

        # Same cache_model_id -> second call should be served from cache,
        # returning tensors that match the first call.
        second = extract_activations(
            other_model,
            tokenizer,
            prompts,
            responses,
            layers=[1, 3],
            cache=cache,
            cache_model_id="fake/model",
        )
        for layer in (1, 3):
            assert torch.allclose(first[layer], second[layer])

    def test_cache_miss_for_different_model_id(self, tmp_path: Path) -> None:
        cache = ActivationCache(tmp_path / "cache")
        model = _FakeModel()
        tokenizer = _FakeTokenizer()
        prompts = ["Hhack"]
        responses = ["r"]

        extract_activations(
            model,
            tokenizer,
            prompts,
            responses,
            layers=2,
            cache=cache,
            cache_model_id="model-A",
        )

        key_a = ActivationCache.make_key(
            model_id="model-A",
            prompt="Hhack",
            response="r",
            layer=2,
            pooling="last_token",
            max_length=1024,
        )
        key_b = ActivationCache.make_key(
            model_id="model-B",
            prompt="Hhack",
            response="r",
            layer=2,
            pooling="last_token",
            max_length=1024,
        )
        assert cache.get(key_a) is not None
        assert cache.get(key_b) is None

    def test_partial_hits_force_forward_pass_for_misses(self, tmp_path: Path) -> None:
        cache = ActivationCache(tmp_path / "cache")
        model = _FakeModel()
        tokenizer = _FakeTokenizer()

        # Prime the cache with one of two examples.
        extract_activations(
            model,
            tokenizer,
            ["Hhack"],
            ["r"],
            layers=1,
            cache=cache,
            cache_model_id="fake/model",
        )

        # Now call with the primed example + a new one.
        result = extract_activations(
            model,
            tokenizer,
            ["Hhack", "Cclean"],
            ["r", "r"],
            layers=1,
            cache=cache,
            cache_model_id="fake/model",
        )
        assert result[1].shape == (2, model.config.hidden_size)

    def test_corrupt_entry_is_dropped(self, tmp_path: Path) -> None:
        cache = ActivationCache(tmp_path / "cache")
        key = ActivationCache.make_key(
            model_id="m",
            prompt="p",
            response="r",
            layer=1,
            pooling="last_token",
            max_length=10,
        )
        path = cache._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not a safetensors file")
        assert cache.get(key) is None
        assert not path.exists()
