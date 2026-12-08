"""Verify explicit loading, cache policy and the point-forecast contract."""

import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from plant_energy_modeler import chronos_forecast as adapter


def test_importing_the_adapter_does_not_load_the_optional_runtime():
    check = """
import sys
from plant_energy_modeler import chronos_forecast
assert not {'chronos', 'torch', 'huggingface_hub', 'transformers'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", check], check=True)


def test_missing_dependencies_are_reported_without_a_download(monkeypatch):
    importer = Mock(side_effect=ModuleNotFoundError("torch"))
    monkeypatch.setattr(adapter, "import_module", importer)
    with pytest.raises(adapter.ChronosUnavailableError, match="dépendances locales"):
        adapter.load_chronos(offline=False)
    importer.assert_called_once_with("torch")


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    snapshot = tmp_path / "weights"
    snapshot.mkdir()
    for file in ("config.json", "generation_config.json", "model.safetensors"):
        (snapshot / file).touch()
    download = Mock(return_value=str(snapshot))
    model = Mock()
    load_weights = Mock(return_value=model)
    torch = SimpleNamespace(
        random=SimpleNamespace(fork_rng=lambda **_kwargs: nullcontext()),
        inference_mode=nullcontext,
        default_generator=Mock(),
        tensor=np.asarray,
    )
    modules = {
        "huggingface_hub": SimpleNamespace(snapshot_download=download),
        "chronos": SimpleNamespace(ChronosPipeline=SimpleNamespace(from_pretrained=load_weights)),
        "torch": torch,
    }
    monkeypatch.setattr(adapter, "import_module", modules.__getitem__)
    return SimpleNamespace(snapshot=snapshot, download=download, load=load_weights, model=model)


@pytest.mark.parametrize("allow_download", [False, True])
def test_optional_download_is_pinned_and_weights_load_only_locally(runtime, allow_download):
    cache = runtime.snapshot.parent
    if allow_download:
        adapter.load_chronos(cache_dir=cache, offline=False)
    else:
        adapter.load_chronos(cache_dir=cache)
    args = runtime.download.call_args.kwargs
    assert args == {
        "repo_id": "amazon/chronos-t5-tiny",
        "revision": adapter.CHRONOS_REVISION,
        "local_files_only": not allow_download,
        "cache_dir": cache,
        "allow_patterns": ["config.json", "generation_config.json", "model.safetensors"],
        "token": False,
    }
    assert len(args["revision"]) == 40
    runtime.load.assert_called_once_with(
        str(runtime.snapshot),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        device_map="cpu",
    )


def test_incomplete_offline_cache_and_failed_download_report_the_issue(runtime):
    (runtime.snapshot / "model.safetensors").unlink()
    with pytest.raises(adapter.ChronosUnavailableError, match="absents du cache local"):
        adapter.load_chronos()
    runtime.download.side_effect = OSError("Connection lost")
    with pytest.raises(adapter.ChronosUnavailableError, match=r"téléchargement.*échoué"):
        adapter.load_chronos(offline=False)
    runtime.load.assert_not_called()


def test_batch_horizons_are_extracted_from_the_median_and_keep_context_order(runtime):
    class Quantiles(np.ndarray):
        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    def generate(rows, *, prediction_length, quantile_levels, num_samples, limit_prediction_length):
        assert quantile_levels == [0.5] and num_samples == 20 and limit_prediction_length
        predicted = rows[:, -1:] + np.arange(1, prediction_length + 1)
        return predicted[:, :, None].view(Quantiles), None

    runtime.model.predict_quantiles.side_effect = generate
    predict = adapter.load_chronos()
    data = np.arange(39, dtype=np.float64).reshape(13, 3)
    values = predict(data, 3)
    np.testing.assert_equal(values, data[:, -1:] + [1, 2, 3])
    assert runtime.model.predict_quantiles.call_count > 1
    assert values.dtype == np.float64
    for horizon in (0, 65, 1.5, True):
        with pytest.raises(ValueError, match="horizon"):
            predict(data, horizon)
    for invalid in (data[:, :0], np.zeros((2, 513)), np.array([1.0, 2.0]), [[np.nan]]):
        with pytest.raises(ValueError):
            predict(invalid, 2)


def test_real_offline_chronos_checkpoint_when_provided():
    cache = os.environ.get("PLANTMV_TEST_CHRONOS_CACHE")
    if not cache:
        pytest.skip("Set PLANTMV_TEST_CHRONOS_CACHE to run the real offline model")
    import torch

    before = torch.get_rng_state().clone()
    predict = adapter.load_chronos(cache_dir=cache, seed=17)
    batch = np.stack([np.linspace(1, 2, 30), np.linspace(60, 80, 30)])
    result = predict(batch, 3)
    assert result.shape == (2, 3) and np.isfinite(result).all()
    assert np.max(result[0]) < np.min(result[1])
    assert not np.allclose(result[0], batch[0, -1])
    np.testing.assert_array_equal(predict(batch, 3), result)
    assert torch.equal(torch.get_rng_state(), before)
