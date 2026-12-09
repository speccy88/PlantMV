"""Scope, chronology, metrics, and device selection for local in-context regression."""

import os

import numpy as np
import pandas as pd
import pytest

from plant_energy_modeler import kumo_tabular as kumo
from plant_energy_modeler.errors import ModelingError


def test_kumo_keeps_separate_context_and_later_queries(monkeypatch):
    rows = pd.DataFrame(
        {
            "T": pd.date_range("2025-01-01", periods=12, freq="h").repeat(2),
            "X": np.arange(24, dtype=float),
            "Régime": ["A", "B"] * 12,
            "Y": np.arange(24, dtype=float),
        },
        index=np.arange(20, 44),
    )
    rows.loc[21, "Y"] = np.nan  # earlier missing label
    rows.loc[23, "X"] = np.inf  # invalid input
    rows.loc[42, "Y"] = np.nan  # later unlabelled row can still be predicted
    rows.loc[43, "T"] = pd.NaT

    def predict(x, y, query, types, size, device):
        assert list(types.items()) == [("X", "numerical"), ("Régime", "categorical")]
        assert len(x) == len(y) == 3
        assert x.index.equals(y.index) and x.index.max() < query.index.min()
        assert rows.loc[x.index, "T"].max() < rows.loc[query.index, "T"].min()
        assert "Y" not in query and "T" not in query
        return query.X.to_numpy(), "cpu"

    monkeypatch.setattr(kumo, "_predict", predict)
    result = kumo.evaluate_kumo(
        rows.sample(frac=1, random_state=7),
        predictors=["X", "Régime"],
        target="Y",
        time_column="T",
        context_limit=3,
        validation_fraction=0.4,
    )
    assert result.metrics == {"MAE": 0, "RMSE": 0, "R²": 1, "Biais": 0}
    assert result.excluded_rows == 3 and result.prediction_only_rows == 1
    assert result.predictions.loc[42, "Période"] == "Prédiction seule"
    assert pd.isna(result.predictions.loc[42, "Résidu"])
    assert result.context_rows == 3 < result.training_rows
    assert result.validation_rows + result.training_rows + 4 == len(rows)
    assert result.baseline_metrics["RMSE"] > 0
    assert result.predictions.Horodatage.is_monotonic_increasing


def test_kumo_invalid_fields_fail_without_loading_weights(monkeypatch):
    monkeypatch.setattr(kumo, "_predict", lambda *args: pytest.fail("unexpected inference"))
    frame = pd.DataFrame({"T": pd.date_range("2025", periods=6), "Y": list(range(6))})
    with pytest.raises(ModelingError, match="colonnes"):
        kumo.evaluate_kumo(frame, predictors=["Y"], target="Y", time_column="T")
    with pytest.raises(ModelingError, match="varient"):
        kumo.evaluate_kumo(frame.assign(X=1), predictors=["X"], target="Y", time_column="T")


def test_explicit_unavailable_cuda_does_not_run_cpu(monkeypatch):
    from types import SimpleNamespace

    torch = SimpleNamespace(
        version=SimpleNamespace(cuda=None), cuda=SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setattr(kumo, "import_module", lambda name: torch if name == "torch" else None)
    with pytest.raises(ModelingError, match="CUDA"):
        kumo._predict(None, None, None, {}, "small", "cuda")


def test_directml_requires_a_runner_and_rejects_other_sizes(monkeypatch):
    from types import SimpleNamespace

    from plant_energy_modeler import kumo_directml

    monkeypatch.setattr(
        kumo_directml,
        "import_module",
        lambda _: SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"]),
    )
    monkeypatch.setattr(kumo_directml, "_graph_path", lambda: pytest.fail("Unexpected download"))
    with pytest.raises(ModelingError, match="indisponible"):
        kumo_directml.directml_session()
    with pytest.raises(ModelingError, match="Small"):
        kumo._predict(None, None, None, {}, "medium", "directml")


@pytest.mark.parametrize(
    "ep_names",
    [
        ["CPUExecutionProvider"],
        ["DmlExecutionProvider", "CPUExecutionProvider"],
    ],
)
def test_directml_verifies_real_graph_assignment(monkeypatch, ep_names):
    from types import SimpleNamespace

    from plant_energy_modeler import kumo_directml

    class Session:
        def __init__(self, path, *, sess_options, providers):
            assert not sess_options.enable_mem_pattern and sess_options.execution_mode == 0
            assert providers == ["DmlExecutionProvider", "CPUExecutionProvider"]

        def disable_fallback(self):
            self.fallback_disabled = True

        def get_provider_graph_assignment_info(self):
            assert self.fallback_disabled
            return [SimpleNamespace(ep_name=n, get_nodes=lambda: ["node"]) for n in ep_names]

    ort = SimpleNamespace(
        get_available_providers=lambda: ["DmlExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(add_session_config_entry=lambda *_: None),
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
        InferenceSession=Session,
    )
    monkeypatch.setattr(kumo_directml, "import_module", lambda _: ort)
    monkeypatch.setattr(kumo_directml, "_graph_path", lambda: "small.onnx")
    if "DmlExecutionProvider" in ep_names:
        _, device = kumo_directml.directml_session()
        assert device == "DirectML + CPU"
    else:
        with pytest.raises(ModelingError, match="Aucune opération"):
            kumo_directml.directml_session()


@pytest.mark.skipif(
    os.environ.get("PLANTMV_TEST_KUMO_WEIGHTS") != "1" or os.environ.get("HF_HUB_OFFLINE") != "1",
    reason="Requires cached official Small and pinned ONNX weights with HF_HUB_OFFLINE=1",
)
def test_cached_onnx_quantiles_match_native_sdm_on_mixed_features():
    """Check normalization and inverse target transforms across multiple query batches."""
    import onnxruntime as ort

    from plant_energy_modeler.kumo_directml import _graph_path, predict_onnx

    rng = np.random.default_rng(2026)
    x = pd.DataFrame({"Flow": rng.normal(size=64), "Regime": rng.choice(["A", "B"], 64)})
    y = (30 + 4 * x.Flow - (x.Regime == "B") * 2).to_frame("Energy")
    x.loc[58, "Regime"] = "C"
    types = {"Flow": "numerical", "Regime": "categorical"}
    context, target, query = x.iloc[:48], y.iloc[:48], x.iloc[48:]
    expected, _ = kumo._predict(context, target, query, types, "small", "cpu")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(_graph_path()), options, providers=["CPUExecutionProvider"])
    actual = predict_onnx(session, context, target, query, types, batch_size=7)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-4)
