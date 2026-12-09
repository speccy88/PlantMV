"""Chronological and tabular comparisons in the predictive process worksheet."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from plant_energy_modeler.analysis_catalog import create_analysis
from plant_energy_modeler.workbench import save_source_snapshot

_APP = Path(__file__).parents[1] / "app.py"


def _field(controls, label):
    return next(control for control in controls if control.label == label)


def _open(tmp_path, monkeypatch, *, dated=True, size=100, goal="forecast"):
    i = np.arange(size)
    frame = pd.DataFrame({"X": i, "Y": 4 * i + 50})
    if dated:
        dates = pd.date_range("2025-01-01", periods=len(i), freq="h")
        frame.insert(1, "Date texte", dates.astype(str))
    source = save_source_snapshot(tmp_path, "test.parquet", frame.to_parquet(index=False))
    create_analysis(tmp_path, "Four", source=source)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(_APP), default_timeout=35).run()
    app.radio(key="workspace_radio").set_value("Modélisation prédictive").run()
    _field(app.radio, "Quel est votre objectif ?").set_value(goal).run()
    assert not app.exception and not app.error
    return app


def _table(app, cols):
    return next(item.value for item in app.dataframe if set(cols) <= set(item.value.columns))


def test_compare_and_forecast_on_the_same_worksheet(tmp_path, monkeypatch):
    app = _open(tmp_path, monkeypatch, goal="predictive")
    assert _field(app.selectbox, "Colonne de temps").options == ["Date texte"]
    _field(app.radio, "Objectif").set_value("Comparer les modèles").run()
    _field(app.button, "Comparer les estimations").click().run()
    assert not app.exception and not app.error
    scores = _table(app, ["Méthode", "Sortie", "RMSE"])
    assert set(scores["Méthode"]) == {"Régression linéaire (OLS)", "Régression Ridge"}
    assert set(scores["Observations"]) == {20}
    assert scores.loc[scores["Méthode"].str.contains("OLS"), "MAE"].item() < 1e-10
    _field(app.number_input, "Pénalité Ridge (alpha)").set_value(2.0).run()
    assert not any("Méthode" in element.value for element in app.dataframe)

    _field(app.radio, "Quel est votre objectif ?").set_value("forecast").run()
    _field(app.selectbox, "Variable à prévoir").set_value("Y")
    _field(app.number_input, "Longueur du contexte (pas)").set_value(12)
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3")
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.exception and not app.error
    metrics = _table(app, ["Horizon", "Origines", "MAE", "RMSE"])
    assert metrics["Origines"].tolist() == [18, 18]
    assert metrics["RMSE"].tolist() == [4.0, 12.0]
    assert metrics["Biais"].tolist() == [4.0, 12.0]
    _field(app.button, "Prévoir après la dernière observation").click().run()
    assert not app.exception and not app.error
    future = next(
        element.value
        for element in app.dataframe
        if {"Ligne origine", "Date cible", "Méthode"} <= set(element.value)
        and "Ligne cible" not in element.value
    )
    assert future["Prévu"].tolist() == [446.0, 446.0]
    assert future["Ligne origine"].tolist() == [99, 99]
    assert all(future["Date origine"] < future["Date cible"])
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 5").run()
    assert not any("Horizon" in element.value for element in app.dataframe)


def test_chronos_weights_only_download_on_explicit_click(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_APP.parent))
    import forecast_view
    from plant_energy_modeler.chronos_forecast import ChronosUnavailableError

    calls = []

    def loader(*, cache_dir, offline, seed):
        calls.append(offline)
        if offline and False not in calls:
            raise ChronosUnavailableError("Poids absents du cache local.")
        return lambda values, horizon: np.repeat(values[:, -1:], horizon, axis=1)

    monkeypatch.setattr(forecast_view, "load_chronos", loader)
    app = _open(tmp_path, monkeypatch)
    _field(app.multiselect, "Méthodes de prévision").set_value(
        ["Persistance", "Chronos T5 Tiny"]
    ).run()
    assert calls == []
    _field(app.button, "Évaluer les prévisions").click().run()
    assert calls == [True]
    assert not app.exception
    assert any("Poids absents" in w.value for w in app.warning)
    assert _table(app, ["Méthode", "RMSE"])["Méthode"].unique().tolist() == ["Persistance"]
    _field(app.button, "Télécharger Chronos depuis Hugging Face").click().run()
    assert calls == [True, False]
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.exception and not app.error and not app.warning
    assert calls == [True, False]
    assert set(_table(app, ["Méthode", "RMSE"])["Méthode"]) == {"Persistance", "Chronos T5 Tiny"}
    _field(app.number_input, "Graine aléatoire").set_value(77).run()
    assert calls == [True, False]
    _field(app.button, "Évaluer les prévisions").click().run()
    assert calls == [True, False, True]
    assert not app.warning and not app.error and not app.exception


def test_undated_source_keeps_both_predictive_views_available(tmp_path, monkeypatch):
    app = _open(tmp_path, monkeypatch, dated=False, goal="predictive")
    assert _field(app.button, "Ajuster le modèle").disabled
    assert any("colonne de dates" in message.value for message in app.info)
    with pytest.raises(StopIteration):
        _field(app.selectbox, "Colonne de temps")


def test_fine_tuning_applies_only_on_request_and_separates_test_and_future(tmp_path, monkeypatch):
    from math import ceil
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(_APP.parent))
    import forecast_view
    from plant_energy_modeler import chronos_tuning, forecast_checkpoints
    from plant_energy_modeler.chronos_tuning import ChronosTuningSummary

    fitted, base_loads, records, restored = [], [], [], []

    class Model:
        def __init__(self, summary):
            self.summary = summary

        def __call__(self, windows, horizon):
            return windows[:, -1:] + np.arange(1, horizon + 1)

    def train(contexts, futures, *, cache_dir, seed, epochs, learning_rate, max_windows):
        summary = ChronosTuningSummary(
            seed=seed,
            epochs=epochs,
            learning_rate=learning_rate,
            max_windows=max_windows,
            training_windows=len(contexts),
            context_length=contexts.shape[1],
            target_length=futures.shape[1],
            updates=epochs * ceil(len(contexts) / 4),
            initial_loss=2,
            final_loss=1.5,
        )
        model = Model(summary)
        fitted.append((model, futures.copy()))
        return model

    def base(*, offline, cache_dir, seed):
        base_loads.append(offline)
        return lambda contexts, horizon: np.repeat(contexts[:, -1:], horizon, axis=1)

    def save(root, *, name, settings, training_end, cadence, utc, model):
        assert model is fitted[1][0]
        record = SimpleNamespace(
            id="checkpoint",
            name=name,
            target=settings.target,
            time_column=settings.time_column,
            cadence_ns=cadence.value,
            context_length=settings.context_length,
            horizons=settings.horizons,
            training_end=training_end.isoformat(),
            utc=utc,
            seed=settings.seed,
        )
        records.append(record)
        return record

    def load(root, item, *, settings, origin, cadence, utc):
        assert item == records[0].id and settings.method == "foundation_tuned"
        assert settings.horizons == [2] and pd.Timedelta(cadence).value == 3600_000_000_000
        assert origin == pd.Timestamp(records[0].training_end) and not utc
        restored.append(item)
        return fitted[1][0]

    monkeypatch.setattr(forecast_view, "load_chronos", base)
    monkeypatch.setattr(chronos_tuning, "tune_chronos", train)
    monkeypatch.setattr(forecast_checkpoints, "save_chronos_checkpoint", save)
    monkeypatch.setattr(
        forecast_checkpoints, "list_chronos_checkpoints", lambda root, *, errors: records
    )
    monkeypatch.setattr(forecast_checkpoints, "load_chronos_checkpoint", load)
    app = _open(tmp_path, monkeypatch)
    _field(app.multiselect, "Méthodes de prévision").set_value(["Chronos T5 Tiny ajusté"]).run()
    _field(app.selectbox, "Variable à prévoir").set_value("X")
    _field(app.number_input, "Longueur du contexte (pas)").set_value(8)
    _field(app.number_input, "Fenêtres d’apprentissage maximales").set_value(4)  # noqa: RUF001
    _field(app.number_input, "Époques Chronos").set_value(1)
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3").run()
    assert not fitted and not base_loads and not records
    _field(app.button, "Ajuster et comparer sur le test").click().run()
    assert not app.error and not app.exception and not app.warning
    assert len(fitted) == 1 and base_loads == [True]
    assert fitted[0][1].shape == (4, 3) and fitted[0][1].max() == 79
    scores = _table(app, ["Méthode", "Horizon", "RMSE"])
    assert set(scores["Méthode"]) == {"Persistance", "Chronos T5 Tiny", "Chronos T5 Tiny ajusté"}
    base_metrics = scores.loc[scores["Méthode"].eq("Chronos T5 Tiny")].set_index("Horizon")
    tuned_metrics = scores.loc[scores["Méthode"].eq("Chronos T5 Tiny ajusté")].set_index("Horizon")
    gains = _table(app, ["Gain de MAE", "Gain de RMSE"]).set_index("Horizon")
    for metric in ["MAE", "RMSE"]:
        np.testing.assert_allclose(
            gains[f"Gain de {metric}"], base_metrics[metric] - tuned_metrics[metric]
        )
    assert _table(app, ["Fenêtres utilisées", "Perte finale"])["Mises à jour"].tolist() == [1]
    assert not any(b.label == "Enregistrer le modèle ajusté" for b in app.button)

    _field(app.button, "Ajuster et prévoir après la dernière observation").click().run()
    assert not app.error and not app.exception and not app.warning
    assert len(fitted) == 2 and fitted[1][1].max() == 99 and not records
    _field(app.text_input, "Nom du modèle ajusté").set_value("Four en régime")
    _field(app.button, "Enregistrer le modèle ajusté").click().run()
    assert not app.exception and len(records) == 1 and not restored
    _field(app.number_input, "Longueur du contexte (pas)").set_value(6).run()
    _field(app.button, "Reprendre les paramètres du modèle").click().run()
    assert _field(app.number_input, "Longueur du contexte (pas)").value == 8
    assert _field(app.text_input, "Horizons de prévision (pas)").value == "1, 3"
    assert not app.warning
    _field(app.text_input, "Horizons de prévision (pas)").set_value("2").run()
    assert not any(b.label == "Enregistrer le modèle ajusté" for b in app.button)
    _field(app.button, "Prévoir avec le modèle enregistré").click().run()
    assert restored == ["checkpoint"] and len(fitted) == 2 and base_loads == [True]
    assert _table(app, ["Modèle", "Date cible"])["Prévu"].tolist() == [101.0]
    assert not app.error and not app.exception


def test_seasonal_and_regularized_forecasts_share_the_metrics_and_origins(tmp_path, monkeypatch):
    app = _open(tmp_path, monkeypatch)
    methods = [
        "Persistance saisonnière",
        "Régression Ridge sur retards",
        "Régression Elastic Net sur retards",
    ]
    _field(app.multiselect, "Méthodes de prévision").set_value(methods).run()
    _field(app.selectbox, "Variable à prévoir").set_value("X")
    _field(app.number_input, "Longueur du contexte (pas)").set_value(12)
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3")
    _field(app.number_input, "Période saisonnière (pas)").set_value(6)
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.exception and not app.error and not app.warning
    scores = _table(app, ["Méthode", "P95 erreur absolue", "MASE"])
    assert set(scores["Méthode"]) == set(methods)
    seasonal = scores[scores["Méthode"] == methods[0]]
    assert seasonal["P95 erreur absolue"].tolist() == [6, 6]
    assert seasonal["MASE"].tolist() == [1, 1]
    assert set(scores["Origines"]) == {18}
    for name in methods[1:]:
        assert (scores.loc[scores["Méthode"] == name, "MASE"] < 1).all()
    assert any("74 paires" in note.value for note in app.caption)
    _field(app.button, "Prévoir après la dernière observation").click().run()
    future = next(
        item.value
        for item in app.dataframe
        if {"Méthode", "Prévu"} <= set(item.value) and "Ligne cible" not in item.value
    )
    assert future.loc[future["Méthode"] == methods[0], "Prévu"].tolist() == [94, 96]
    _field(app.number_input, "Pénalité Ridge (prévision)").set_value(0.0).run()
    assert not any("MASE" in table.value for table in app.dataframe)
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.exception and not app.error
    assert any("pénalité" in warning.value for warning in app.warning)
    assert set(_table(app, ["MASE", "Méthode"])["Méthode"]) == {methods[0], methods[2]}
    # An undefined scale only affects MASE; other metrics remain reportable.
    _field(app.number_input, "Période saisonnière (pas)").set_value(100)
    _field(app.button, "Évaluer les prévisions").click().run()
    scores = _table(app, ["Méthode", "MASE"])
    assert set(scores["Méthode"]) == {methods[2]} and scores["MASE"].isna().all()
    assert scores["P95 erreur absolue"].notna().all()
    assert any("MASE indisponible" in note.value for note in app.caption)


def test_ttm_download_context_evaluation_and_full_history_tuning(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from plant_energy_modeler import granite_forecast

    calls, fits = [], []

    def load(*, offline, cache_dir, seed):
        calls.append(offline)
        if offline and False not in calls:
            raise RuntimeError("Poids TTM absents du cache.")
        return lambda contexts, horizon: np.repeat(contexts[:, -1:], horizon, axis=1)

    class Tuned:
        def __init__(self, epochs, learning_rate):
            self.summary = SimpleNamespace(
                epochs=epochs,
                learning_rate=learning_rate,
                updates=1,
                initial_loss=2,
                final_loss=1.5,
            )

        def __call__(self, contexts, horizon):
            return contexts[:, -1:] + np.arange(1, horizon + 1)

    def train(contexts, futures, *, cache_dir, seed, epochs, learning_rate, max_windows):
        assert False in calls and contexts.shape == (4, 512) and futures.shape == (4, 3)
        assert max_windows == 4 and epochs == 1
        fits.append(futures.copy())
        return Tuned(epochs, learning_rate)

    monkeypatch.setattr(granite_forecast, "load_granite", load)
    monkeypatch.setattr(granite_forecast, "tune_granite", train)
    app = _open(tmp_path, monkeypatch, size=720)
    base, tuned = "Granite TTM R2", "Granite TTM R2 ajusté"
    _field(app.multiselect, "Méthodes de prévision").set_value(["Persistance", base]).run()
    _field(app.selectbox, "Variable à prévoir").set_value("X")
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3")
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not calls and any("512" in message.value for message in app.warning)
    assert set(_table(app, ["Méthode", "MAE"])["Méthode"]) == {"Persistance"}
    _field(app.button, "Utiliser un contexte de 512 pas").click().run()
    assert _field(app.number_input, "Longueur du contexte (pas)").value == 512
    _field(app.button, "Évaluer les prévisions").click().run()
    assert calls == [True] and any("absents" in w.value for w in app.warning)
    _field(app.button, "Télécharger TTM depuis Hugging Face").click().run()
    assert calls == [True, False] and not fits and not app.exception
    _field(app.multiselect, "Méthodes de prévision").set_value([tuned]).run()
    _field(app.number_input, "Fenêtres d’apprentissage maximales TTM").set_value(4)  # noqa: RUF001
    _field(app.number_input, "Époques TTM").set_value(1)
    _field(app.button, "Ajuster et comparer sur le test").click().run()
    assert not app.exception and not app.error and not app.warning
    assert calls == [True, False] and len(fits) == 1 and fits[0].max() == 575
    scores = _table(app, ["Méthode", "P95 erreur absolue", "RMSE", "MASE"])
    assert set(scores["Méthode"]) == {"Persistance", base, tuned}
    assert set(scores["Origines"]) == {142}
    assert _table(app, ["Gain de MAE"])["Gain de MAE"].tolist() == [1, 3]
    assert any("quadratiques moyennes" in note.value for note in app.caption)
    _field(app.button, "Ajuster et prévoir après la dernière observation").click().run()
    assert len(fits) == 2 and fits[1].max() == 719
    future = next(
        item.value
        for item in app.dataframe
        if {"Méthode", "Prévu"} <= set(item.value) and "Ligne cible" not in item.value
    )
    assert set(future["Méthode"]) == {tuned} and future["Prévu"].tolist() == [720, 722]
    assert not any(b.label == "Enregistrer le modèle ajusté" for b in app.button)
    assert not app.exception and not app.error


def test_calendar_test_slices_target_dates_and_preserves_future(tmp_path, monkeypatch):
    from datetime import datetime

    app = _open(tmp_path, monkeypatch)
    _field(app.selectbox, "Variable à prévoir").set_value("X")
    _field(app.number_input, "Longueur du contexte (pas)").set_value(8)
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3")
    _field(app.selectbox, "Définition du test").set_value("Dates de début et de fin").run()
    start, end = datetime(2025, 1, 3), datetime(2025, 1, 4)
    _field(app.datetime_input, "Début du test (inclus)").set_value(start)
    _field(app.datetime_input, "Fin du test (exclue)").set_value(end)
    _field(app.button, "Évaluer les prévisions").click().run()
    assert not app.error and not app.warning and not app.exception
    details = _table(app, ["Ligne origine", "Ligne cible", "Méthode"])
    assert details["Date cible"].min() == start and details["Date cible"].max() < end
    assert details["Ligne origine"].min() == 47 and details["Ligne cible"].max() == 71
    scores = _table(app, ["Origines", "MAE", "MASE"])
    assert scores["Origines"].tolist() == [22, 22]
    assert any("24 paires" in note.value for note in app.caption)
    _field(app.button, "Prévoir après la dernière observation").click().run()
    _field(app.datetime_input, "Fin du test (exclue)").set_value(start).run()
    assert _field(app.button, "Évaluer les prévisions").disabled and not app.exception
    assert not any("Ligne cible" in table.value for table in app.dataframe)
    assert _table(app, ["Ligne origine", "Date cible"])["Ligne origine"].tolist() == [99, 99]


def test_bolt_compares_without_training_and_keeps_download_separate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(_APP.parent))
    import forecast_view
    from plant_energy_modeler import chronos_bolt

    calls = []

    def loader(*, offline, cache_dir, seed):
        calls.append(offline)
        if offline and False not in calls:
            raise RuntimeError("Cache Bolt manquant.")
        return lambda batch, horizon: batch[:, -1:] + np.arange(1, horizon + 1)

    monkeypatch.setattr(chronos_bolt, "load_bolt", loader)
    monkeypatch.setattr(forecast_view, "load_chronos", lambda **kwargs: pytest.fail("Charge T5"))
    app = _open(tmp_path, monkeypatch)
    label = "Chronos-Bolt Tiny"
    _field(app.multiselect, "Méthodes de prévision").set_value(["Persistance", label]).run()
    _field(app.selectbox, "Variable à prévoir").set_value("X")
    _field(app.text_input, "Horizons de prévision (pas)").set_value("1, 3")
    assert not calls
    assert not any("Ajuster et comparer" in button.label for button in app.button)
    _field(app.button, "Évaluer les prévisions").click().run()
    assert calls == [True] and any("Cache Bolt manquant" in item.value for item in app.warning)
    assert set(_table(app, ["Méthode", "RMSE"])["Méthode"]) == {"Persistance"}
    _field(app.button, "Télécharger Chronos-Bolt depuis Hugging Face").click().run()
    assert calls == [True, False]
    _field(app.button, "Évaluer les prévisions").click().run()
    scores = _table(app, ["Méthode", "Horizon", "RMSE", "MASE"])
    assert set(scores["Méthode"]) == {"Persistance", label}
    assert scores.loc[scores["Méthode"] == label, "MASE"].tolist() == [0, 0]
    _field(app.button, "Prévoir après la dernière observation").click().run()
    future = next(
        item.value
        for item in app.dataframe
        if {"Méthode", "Prévu"} <= set(item.value) and "Ligne cible" not in item.value
    )
    assert future.loc[future["Méthode"] == label, "Prévu"].tolist() == [100, 102]
    _field(app.text_input, "Horizons de prévision (pas)").set_value("65")
    _field(app.button, "Prévoir après la dernière observation").click().run()
    assert any("64 pas" in item.value for item in app.warning) and calls == [True, False]
    assert not app.error and not app.exception
