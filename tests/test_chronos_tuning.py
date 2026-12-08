"""Exercise supervised tuning with the local T5 runtime and independent weights."""

import hashlib
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from plant_energy_modeler import chronos_tuning as tuning
from plant_energy_modeler.chronos_forecast import CHRONOS_REVISION, ChronosUnavailableError


def test_import_and_invalid_requests_do_not_load_optional_dependencies(monkeypatch):
    code = """
import sys
from plant_energy_modeler import chronos_tuning
assert not {'torch', 'transformers', 'chronos', 'huggingface_hub'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    monkeypatch.setattr(tuning, "_chronos_runtime", lambda: pytest.fail("unexpected model load"))
    x = np.ones((3, 7))
    y = np.ones((3, 2))
    for settings in ({"learning_rate": 0}, {"epochs": 11}, {"max_windows": 513}, {"seed": -1}):
        with pytest.raises(ValueError):
            tuning.tune_chronos(x, y, **settings)
    for contexts, targets in ((x[:0], y), (x, y[:1]), (x, y[:, :0]), (x, y * np.nan)):
        with pytest.raises(ValueError):
            tuning.tune_chronos(contexts, targets)


@pytest.fixture(scope="module")
def local_checkpoint(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("chronos")
    if official := os.getenv("PLANTMV_TEST_CHRONOS_CACHE"):
        cache = Path(official)
    else:
        # Make a complete offline fixture with the real T5 architecture and tokenizer.
        cache = tmp_path_factory.mktemp("hub")
    path = cache / "models--amazon--chronos-t5-tiny" / "snapshots" / CHRONOS_REVISION
    if not official:
        config = transformers.T5Config(
            vocab_size=4096,
            d_model=256,
            d_ff=1024,
            d_kv=64,
            num_heads=4,
            num_layers=4,
            num_decoder_layers=4,
            decoder_start_token_id=0,
            initializer_factor=0.05,
        )
        config.chronos_config = {
            "tokenizer_class": "MeanScaleUniformBins",
            "tokenizer_kwargs": {
                "low_limit": -15.0,
                "high_limit": 15.0,
            },
            "context_length": 512,
            "prediction_length": 64,
            "n_tokens": 4096,
            "n_special_tokens": 2,
            "pad_token_id": 0,
            "eos_token_id": 1,
            "use_eos_token": True,
            "model_type": "seq2seq",
            "num_samples": 20,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 1.0,
        }
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(89)
            transformers.T5ForConditionalGeneration(config).save_pretrained(path)
    return cache, path


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dataset_loss(path, contexts, futures):
    import torch
    from chronos import ChronosPipeline

    pipeline = ChronosPipeline.from_pretrained(str(path), local_files_only=True)
    tokenizer = replace(
        pipeline.model.config, prediction_length=futures.shape[1]
    ).create_tokenizer()
    inputs, mask, scale = pipeline.tokenizer.context_input_transform(torch.from_numpy(contexts))
    targets, valid = tokenizer.label_input_transform(torch.from_numpy(futures), scale)
    pipeline.model.eval()
    with torch.inference_mode():
        return pipeline.model.model(
            input_ids=inputs, attention_mask=mask, labels=targets.masked_fill(~valid, -100)
        ).loss.item()


def test_cpu_fit_updates_encoder_decoder_and_roundtrips_without_touching_base(
    tmp_path, local_checkpoint, monkeypatch
):
    import torch
    from safetensors import safe_open

    cache, base = local_checkpoint
    base_hashes = {f.name: _digest(f) for f in base.iterdir()}
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    rng = np.random.default_rng(71)
    contexts = rng.normal(3, 1, (8, 9))
    futures = rng.normal(-3, 2, (8, 2))
    selected = [0, 1, 3, 5, 7]
    seed = torch.get_rng_state().clone()
    model = tuning.tune_chronos(contexts, futures, cache_dir=cache, epochs=2, max_windows=5)
    assert torch.equal(torch.get_rng_state(), seed)
    summary = model.summary
    assert (summary.training_windows, summary.updates, summary.epochs) == (5, 4, 2)
    assert (summary.context_length, summary.target_length) == (9, 2)
    assert summary.initial_loss != summary.final_loss
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="cache source"):
        model.save_pretrained(base / "affinage-interdit")
    saved = model.save_pretrained(tmp_path / "ajuste")
    with pytest.raises(ValueError, match="nouveau dossier"):
        model.save_pretrained(saved)
    assert {f.name for f in saved.iterdir()} == {
        "tuning.json",
        "model.safetensors",
        "config.json",
        "generation_config.json",
    }
    with (
        safe_open(base / "model.safetensors", framework="np") as before,
        safe_open(saved / "model.safetensors", framework="np") as after,
    ):
        for side in ("encoder", "decoder"):
            key = f"{side}.block.0.layer.0.SelfAttention.q.weight"
            assert not np.array_equal(before.get_tensor(key), after.get_tensor(key))
    assert summary.initial_loss == pytest.approx(
        _dataset_loss(base, contexts[selected], futures[selected]), rel=2e-6
    )
    assert summary.final_loss == pytest.approx(
        _dataset_loss(saved, contexts[selected], futures[selected]), rel=2e-6
    )
    # Running the same budget of evenly-spaced windows yields identical weights/predictions.
    repeated = tuning.tune_chronos(
        contexts[selected], futures[selected], cache_dir=cache, epochs=2, max_windows=5
    )
    assert repeated.summary == summary
    prediction = model(contexts[:2], 2)
    np.testing.assert_array_equal(prediction, repeated(contexts[:2], 2))
    monkeypatch.setattr(tuning, "_base_snapshot", lambda *a, **kw: pytest.fail("unexpected Hub"))
    restored = tuning.load_tuned_chronos(saved)
    assert restored.summary == summary
    np.testing.assert_array_equal(prediction, restored(contexts[:2], 2))
    assert {f.name: _digest(f) for f in base.iterdir()} == base_hashes


def test_uncached_tuning_is_always_offline(monkeypatch, tmp_path):
    def missing_snapshot(hub, cache, *, offline):
        assert offline is True and cache == tmp_path
        raise ChronosUnavailableError("cache manquant")

    monkeypatch.setattr(tuning, "_chronos_runtime", lambda: (None, None, None))
    monkeypatch.setattr(tuning, "_base_snapshot", missing_snapshot)
    with pytest.raises(ChronosUnavailableError, match="cache manquant"):
        tuning.tune_chronos(np.ones((2, 4)), np.ones((2, 1)), cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
