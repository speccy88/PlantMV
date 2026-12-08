"""Check the pinned, offline-only-by-default Bolt p50 forecast path."""

import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from plant_energy_modeler import chronos_bolt as bolt


def test_importing_bolt_does_not_load_the_ml_runtime():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from plant_energy_modeler import chronos_bolt
assert not {'torch', 'transformers', 'chronos', 'huggingface_hub'}.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("offline", [True, False])
def test_download_policy_and_p50_batch_selection(tmp_path, monkeypatch, offline):
    class Quantiles(np.ndarray):
        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    def infer(data, *, prediction_length, quantile_levels, limit_prediction_length):
        assert limit_prediction_length and quantile_levels == [0.5]
        median = data[:, -1:] + np.arange(prediction_length)
        return median[:, :, None].view(Quantiles), np.zeros_like(median)

    model = Mock()
    model.predict_quantiles.side_effect = infer
    factory = Mock(return_value=model)
    torch = SimpleNamespace(
        random=SimpleNamespace(fork_rng=lambda **_: nullcontext()),
        default_generator=Mock(),
        inference_mode=nullcontext,
        tensor=lambda value, device: np.asarray(value),
    )
    fake_hub = object()
    monkeypatch.setattr(
        bolt,
        "_chronos_runtime",
        lambda: (
            torch,
            SimpleNamespace(ChronosBoltPipeline=SimpleNamespace(from_pretrained=factory)),
            fake_hub,
        ),
    )
    verified = Mock(return_value=tmp_path)
    monkeypatch.setattr(bolt, "verified_snapshot", verified)
    predict = bolt.load_bolt(cache_dir=tmp_path, **({} if offline else {"offline": False}))
    verified.assert_called_once_with(
        fake_hub,
        "amazon/chronos-bolt-tiny",
        bolt.BOLT_REVISION,
        bolt._DIGESTS,
        cache_dir=tmp_path,
        offline=offline,
    )
    factory.assert_called_once_with(
        str(tmp_path),
        device_map="cpu",
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
    )
    rows = np.arange(37, dtype=float).reshape(37, 1)
    np.testing.assert_array_equal(predict(rows, 2), rows + np.arange(2))
    assert model.predict_quantiles.call_count == 2
    for invalid in (0, 65, False, 2.5):
        with pytest.raises(ValueError):
            predict(rows, invalid)
    for bad in (np.zeros((1, 0)), np.zeros((1, 2049)), np.array([1.0]), np.array([[np.nan]])):
        with pytest.raises(ValueError):
            predict(bad, 3)


def test_official_bolt_cpu_matches_native_median_when_cached():
    path = os.getenv("PLANTMV_TEST_BOLT_CACHE")
    if path is None:
        pytest.skip("Set PLANTMV_TEST_BOLT_CACHE to exercise the real offline checkpoint")
    import torch
    from chronos import ChronosBoltPipeline

    original = torch.get_rng_state().clone()
    forecast = bolt.load_bolt(cache_dir=path, seed=8)
    directory = Path(path) / "models--amazon--chronos-bolt-tiny" / "snapshots" / bolt.BOLT_REVISION
    with torch.random.fork_rng(devices=[]):
        native = ChronosBoltPipeline.from_pretrained(
            str(directory),
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            device_map="cpu",
        )
    rows = np.stack([np.linspace(10, 50, 2048), np.linspace(110, 70, 2048)])
    for length in (1, 2048):
        x = rows[:, :length]
        predictions = forecast(x, 64)
        assert predictions.shape == (len(x), 64) and np.isfinite(predictions).all()
        raw = native.predict(torch.tensor(x, dtype=torch.float32), prediction_length=64)
        p50 = native.model.config.chronos_config["quantiles"].index(0.5)
        np.testing.assert_array_equal(predictions, raw[:, p50, :].cpu().numpy())
    np.testing.assert_array_equal(forecast(rows, 4), predictions[:, :4])
    assert torch.equal(original, torch.get_rng_state())
