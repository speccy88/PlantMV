"""Verify native TTM inference, checkpoint integrity and isolation of decoder training."""

import hashlib
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from plant_energy_modeler import granite_forecast as granite


def test_import_does_not_load_or_download_optional_models():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from plant_energy_modeler import granite_forecast
assert not {'torch', 'transformers', 'tsfm_public', 'huggingface_hub'}.intersection(sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("offline", [True, False])
def test_hub_only_fetches_verified_weights_and_config(tmp_path, monkeypatch, offline):
    checksums = {}
    for name in ("config.json", "model.safetensors"):
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        checksums[name] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(granite, "_DIGESTS", checksums)
    hub = Mock()
    hub.snapshot_download.return_value = str(tmp_path)
    assert granite._checkpoint(hub, tmp_path, offline) == tmp_path
    hub.snapshot_download.assert_called_once_with(
        repo_id="ibm-granite/granite-timeseries-ttm-r2",
        revision=granite.GRANITE_REVISION,
        allow_patterns=["config.json", "model.safetensors"],
        cache_dir=tmp_path,
        local_files_only=offline,
        token=False,
    )
    (tmp_path / "model.safetensors").write_bytes(b"incomplete")
    with pytest.raises(granite.GraniteUnavailableError, match="SHA-256"):
        granite._checkpoint(hub, tmp_path, offline)


@pytest.mark.parametrize(
    "report",
    [
        {"missing_keys": ["backbone.encoder.weight"]},
        {"missing_keys": ["head.projection.weight"]},
        {"mismatched_keys": ["decoder.decoder_block.weight"]},
        {"unexpected_keys": ["unknown_layer.weight"]},
    ],
)
def test_weight_mismatches_are_rejected_even_when_adapting_the_decoder(
    tmp_path, monkeypatch, report
):
    torch = SimpleNamespace(
        random=SimpleNamespace(fork_rng=lambda **_: nullcontext()), default_generator=Mock()
    )
    factory = Mock(return_value=(Mock(), report))
    runtime = {
        "torch": torch,
        "huggingface_hub": Mock(),
        "tsfm_public.models.tinytimemixer": SimpleNamespace(
            TinyTimeMixerForPrediction=SimpleNamespace(from_pretrained=factory)
        ),
    }
    monkeypatch.setattr(granite, "import_module", runtime.__getitem__)
    monkeypatch.setattr(granite, "_checkpoint", lambda *args: tmp_path)
    with pytest.raises(granite.GraniteUnavailableError, match="paramètres chargés"):
        granite._load(2, tmp_path, True, 42, mix=True)
    assert factory.call_args.kwargs["local_files_only"] is True
    assert factory.call_args.kwargs["trust_remote_code"] is False
    assert factory.call_args.kwargs["use_safetensors"] is True


def test_invalid_windows_targets_and_settings_fail_before_loading_weights(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unexpected weights load")

    monkeypatch.setattr(granite, "_load", fail)
    x = np.ones((3, 512, 2))
    y = np.ones((3, 2, 1))
    for targets in ([1, 1], [], [-1], [2], [False]):
        with pytest.raises(ValueError):
            granite.load_granite_channels(num_channels=2, target_indices=targets)
    for contexts, futures in (
        (x[:, :511], y),
        (x[:, :0], y),
        (x, y[:1]),
        (x, y[:, :, :0]),
        (x, np.ones((3, 97, 1))),
        (x, y * np.nan),
        (x * np.inf, y),
    ):
        with pytest.raises(ValueError):
            granite.tune_granite_channels(contexts, futures, target_indices=[0])
    with pytest.raises(ValueError):
        granite.tune_granite_channels(x, y, target_indices=[0], max_windows=0)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    ttm = pytest.importorskip("tsfm_public.models.tinytimemixer")
    if path := os.getenv("PLANTMV_TEST_GRANITE_CACHE"):
        return Path(path)
    # Exercise the installed IBM classes in the offline test suite, using synthetic weights.
    # The separate checksum tests cover the boundary used for real Hub snapshots.
    config = ttm.TinyTimeMixerConfig(
        context_length=512,
        prediction_length=96,
        patch_length=64,
        patch_stride=64,
        num_input_channels=1,
        d_model=32,
        decoder_d_model=16,
        num_layers=1,
        decoder_num_layers=1,
        adaptive_patching_levels=0,
    )
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(89)
        ttm.TinyTimeMixerForPrediction(config).save_pretrained(tmp_path)
    monkeypatch.setattr(granite, "_checkpoint", lambda *args: tmp_path)
    return tmp_path


def test_single_target_matches_native_forecast_and_keeps_backbone_frozen(cache):
    import torch

    rng = np.random.default_rng(27)
    x = rng.normal(size=(12, 512))
    y = rng.normal(size=(12, 3))
    original_rng = torch.get_rng_state().clone()
    base = granite.load_granite(cache_dir=cache)
    before = base(x[:2], 96)
    with torch.inference_mode():
        native = (
            base._model(
                past_values=torch.tensor(x[:2, :, None], dtype=torch.float32), return_loss=False
            )
            .prediction_outputs[:, :, 0]
            .numpy()
        )
    np.testing.assert_array_equal(before, native)
    for shape in ((0, 511), (1, 513)):
        with pytest.raises(ValueError, match="512"):
            base(np.zeros(shape), 3)
    for invalid in (0, 97, 1.0, True):
        with pytest.raises(ValueError, match="horizon"):
            base(x[:2], invalid)
    with pytest.raises(ValueError, match="finies"):
        base(x[:1] * np.nan, 1)
    tuned = granite.tune_granite(x, y, cache_dir=cache, epochs=1, max_windows=10)
    indices = np.linspace(0, len(x) - 1, 10, dtype=np.intp)
    assert tuned.summary.training_windows == 10 and tuned.summary.updates == 2
    assert not tuned.summary.standardized_loss
    assert tuned.summary.initial_loss == pytest.approx(
        np.mean((base(x[indices], 3) - y[indices]) ** 2), rel=2e-6
    )
    assert tuned.summary.final_loss == pytest.approx(
        np.mean((tuned(x[indices], 3) - y[indices]) ** 2), rel=2e-6
    )
    assert not tuned._model.backbone.training
    for name, tensor in tuned._model.backbone.named_parameters():
        assert not tensor.requires_grad and tensor.grad is None
        assert torch.equal(tensor, dict(base._model.backbone.named_parameters())[name])
    for component in ("decoder", "head"):
        after = dict(getattr(tuned._model, component).named_parameters())
        assert any(
            not torch.equal(param, after[n])
            for n, param in getattr(base._model, component).named_parameters()
        )
    np.testing.assert_array_equal(base(x[:2], 96), before)
    np.testing.assert_array_equal(granite.load_granite(cache_dir=cache)(x[:2], 96), before)
    assert torch.equal(torch.get_rng_state(), original_rng)


def test_mixed_decoder_uses_only_past_covariates_and_returns_targets_in_selected_order(cache):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 512, 3))
    y = rng.normal(size=(6, 3, 2)) * [2.0, 19.0]
    base = granite.load_granite_channels(cache_dir=cache, num_channels=3, target_indices=[2, 0])
    expected = base(x, 3)
    perturbed = x.copy()
    perturbed[:, :, 1] = rng.normal(size=(len(x), 512))
    np.testing.assert_array_equal(base(perturbed, 3), expected)
    scalar = granite.load_granite(cache_dir=cache)
    for column, index in enumerate((2, 0)):
        np.testing.assert_allclose(expected[:, :, column], scalar(x[:, :, index], 3), atol=3e-5)
    tuned = granite.tune_granite_channels(
        x, y, target_indices=[2, 0], cache_dir=cache, max_windows=4, epochs=2, seed=23
    )
    selected = np.linspace(0, len(x) - 1, 4, dtype=np.intp)
    again = granite.tune_granite_channels(
        x[selected],
        y[selected],
        target_indices=[2, 0],
        cache_dir=cache,
        max_windows=4,
        epochs=2,
        seed=23,
    )
    assert tuned.summary == again.summary and tuned.summary.standardized_loss
    assert tuned._model.config.decoder_mode == "mix_channel"
    assert not tuned._model.backbone.training
    results = tuned(x, 3)
    np.testing.assert_array_equal(results, again(x, 3))
    assert np.any(np.abs(results - tuned(perturbed, 3)) > 1e-6)
    std = y[selected].std(axis=(0, 1))
    mse = np.mean(((results[selected] - y[selected]) / std) ** 2)
    assert tuned.summary.final_loss == pytest.approx(mse, rel=2e-6)
