import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler import chronos_tuning
from plant_energy_modeler.chronos_tuning import ChronosTuningSummary
from plant_energy_modeler.errors import ConfigurationError, PersistenceError
from plant_energy_modeler.forecast_checkpoints import (
    list_chronos_checkpoints,
    load_chronos_checkpoint,
    save_chronos_checkpoint,
)
from plant_energy_modeler.forecasting import ForecastSettings


class LocalWeights:
    def __init__(self, *, invalid=False):
        self.invalid = invalid
        self.summary = ChronosTuningSummary(
            seed=4,
            epochs=1,
            max_windows=4,
            training_windows=4,
            context_length=3,
            target_length=4,
            updates=1,
            initial_loss=2.0,
            final_loss=1.5,
        )

    def save_pretrained(self, directory: Path) -> Path:
        tensors = pytest.importorskip("safetensors.numpy")
        directory.mkdir()
        for filename in ["config.json", "generation_config.json"]:
            (directory / filename).write_text("{}", encoding="utf-8")
        (directory / "tuning.json").write_text(self.summary.model_dump_json(), encoding="utf-8")
        if self.invalid:
            (directory / "model.safetensors").write_bytes(b"arbitrary bytes")
        else:
            tensors.save_file(
                {"weights": np.arange(4, dtype="float32")}, directory / "model.safetensors"
            )
        return directory


def config(**updates):
    return ForecastSettings(
        **{
            "target": "Vapeur",
            "time_column": "Time",
            "context_length": 3,
            "horizons": [1, 4],
            "method": "foundation_tuned",
            "seed": 4,
            **updates,
        }
    )


def options():
    return {"settings": config(), "utc": True, "cadence": pd.Timedelta(5, unit="min")}


def save(workspace, **updates):
    return save_chronos_checkpoint(
        workspace,
        **{
            **options(),
            "name": "Modèle été",
            "model": LocalWeights(),
            "training_end": pd.Timestamp("2025-11-02T01:00:00.000000123-04:00"),
            **updates,
        },
    )


def test_old_project_listing_is_read_only_and_invalid_ids_are_rejected(tmp_path):
    absent = tmp_path / "analysis"
    assert list_chronos_checkpoints(absent) == [] and not absent.exists()
    with pytest.raises(ConfigurationError, match="Identifiant"):
        load_chronos_checkpoint(absent, "../autre", origin="2025-01-01", **options())
    assert not absent.exists()


def test_concurrent_independent_saves_and_compatible_future_reuse(tmp_path, monkeypatch):
    project = tmp_path / "ana"
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(lambda _: save(project), range(2)))
    assert {record.id for record in records} == {r.id for r in list_chronos_checkpoints(project)}
    assert records[0].id != records[1].id
    record = records[0]
    assert record.training_end == "2025-11-02T05:00:00.000000123"
    assert record.tuning == LocalWeights().summary
    assert not (tmp_path / "other").exists()
    with pytest.raises(PersistenceError, match="manifeste"):
        load_chronos_checkpoint(
            tmp_path / "other", record.id, origin=record.training_end, **options()
        )
    calls = []

    def restore(path, *, seed):
        calls.append((path, seed))
        return object()

    monkeypatch.setattr(chronos_tuning, "load_tuned_chronos", restore)
    load_chronos_checkpoint(
        project,
        record.id,
        settings=config(horizons=[2]),
        utc=True,
        cadence=pd.Timedelta(5, unit="min"),
        origin=record.training_end,
    )
    assert calls == [(project / "chronos_checkpoints" / record.id / "model", 4)]
    for changes in [
        {"settings": config(target="Pression")},
        {"settings": config(time_column="Autre date")},
        {"settings": config(context_length=2)},
        {"settings": config(horizons=[5])},
        {"settings": config(method="foundation")},
        {"cadence": pd.Timedelta(10, unit="min")},
        {"utc": False},
        {"origin": "2025-11-02T05:00:00.000000122"},
    ]:
        with pytest.raises(ConfigurationError):
            load_chronos_checkpoint(
                project, record.id, **{**options(), "origin": record.training_end, **changes}
            )
    assert len(calls) == 1


def test_partial_write_checksum_and_manifest_errors(tmp_path):
    first = save(tmp_path)
    store = tmp_path / "chronos_checkpoints"
    with pytest.raises(PersistenceError, match="safetensors"):
        save(tmp_path, model=LocalWeights(invalid=True))
    assert list_chronos_checkpoints(tmp_path) == [first]
    assert not any(path.name.startswith(".enregistrement") for path in store.iterdir())
    second = save(tmp_path)
    weights = store / first.id / "model" / "model.safetensors"
    weights.write_bytes(weights.read_bytes() + b"x")
    with pytest.raises(PersistenceError, match="changé"):
        load_chronos_checkpoint(tmp_path, first.id, origin=first.training_end, **options())
    manifest = store / first.id / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["base_revision"] = "main"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    errors = []
    assert list_chronos_checkpoints(tmp_path, errors=errors) == [second]
    assert len(errors) == 1 and first.id in errors[0]


def test_symlinked_store_and_weights_are_rejected(tmp_path):
    project, external = tmp_path / "analysis", tmp_path / "external"
    project.mkdir()
    external.mkdir()
    store = project / "chronos_checkpoints"
    store.symlink_to(external, target_is_directory=True)
    with pytest.raises(PersistenceError, match="directement dans"):
        save(project)
    assert list(external.iterdir()) == []
    store.unlink()
    record = save(project)
    file = store / record.id / "model" / "model.safetensors"
    file.rename(external / "weights")
    file.symlink_to(external / "weights")
    with pytest.raises(PersistenceError, match="directement dans"):
        load_chronos_checkpoint(project, record.id, origin=record.training_end, **options())


def test_real_tuned_weights_predict_identically_after_reopening(tmp_path):
    cache = os.environ.get("PLANTMV_TEST_CHRONOS_CACHE")
    if not cache:
        pytest.skip("Set PLANTMV_TEST_CHRONOS_CACHE to run the real offline model")
    signals = np.sin(np.arange(13, dtype=float))
    windows = np.lib.stride_tricks.sliding_window_view(signals, 7)[:4]
    trained = chronos_tuning.tune_chronos(
        windows[:, :3], windows[:, 3:], epochs=1, seed=4, max_windows=4, cache_dir=cache
    )
    record = save(tmp_path, model=trained)
    restored = load_chronos_checkpoint(tmp_path, record.id, origin=record.training_end, **options())
    context = np.array([[0.3, -0.1, 0.2]])
    np.testing.assert_array_equal(restored(context, 4), trained(context, 4))
