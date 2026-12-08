# ruff: noqa: RUF001
"""Forecast evaluation and projections from the last observation on a predictive worksheet."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from plant_energy_modeler.chronos_forecast import (
    CHRONOS_CONTEXT_LIMIT,
    CHRONOS_HORIZON_LIMIT,
    CHRONOS_MODEL_ID,
    ChronosForecaster,
    ChronosUnavailableError,
    load_chronos,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.forecasting import ForecastResult, ForecastSettings, evaluate_forecast
from plot_view import display_plotly

_METHODS = {"Persistance": "persistence", "Réseau GRU": "gru", "Chronos T5 Tiny": "foundation"}


def _horizons(text: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in text.split(",")]
    except ValueError as exc:
        raise ValueError("Saisissez des horizons entiers séparés par des virgules.") from exc
    if not values or min(values) <= 0 or len(set(values)) != len(values):
        raise ValueError("Les horizons doivent être des nombres de pas positifs et distincts.")
    return sorted(values)


def _chronos(cache: str, seed: int, *, download: bool = False) -> ChronosForecaster:
    cached = st.session_state.get("_forecast_chronos_cpu")
    stamp = (cache, seed)
    if not download and cached is not None and cached[0] == stamp:
        return cached[1]
    model = load_chronos(
        cache_dir=Path(cache).expanduser() if cache else None, offline=not download, seed=seed
    )
    st.session_state["_forecast_chronos_cpu"] = (stamp, model)
    return model


def _chronos_controls(key: str, seed: int) -> str:
    with st.expander("Modèle Hugging Face", expanded=True):
        st.caption(
            f"Chronos utilise les poids de {CHRONOS_MODEL_ID} dans le cache local. "
            f"Le contexte accepte jusqu’à {CHRONOS_CONTEXT_LIMIT} observations "
            f"et l’horizon jusqu’à {CHRONOS_HORIZON_LIMIT} pas. Le calcul utilise le CPU."
        )
        cache = st.text_input(
            "Dossier du cache Hugging Face (facultatif)",
            key=f"forecast_hf_cache_{key}",
            placeholder="Cache Hugging Face de cette installation",
        ).strip()
        if find_spec("chronos") is None:
            st.info("Activez Chronos avec `uv sync --extra ui --extra huggingface`.")
        if st.button("Télécharger Chronos depuis Hugging Face", key=f"forecast_fetch_{key}"):
            try:
                with st.spinner("Téléchargement et chargement des poids…"):
                    _chronos(cache, seed, download=True)
            except (ChronosUnavailableError, OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                for run in ("test", "future"):
                    result_key = f"forecast_result_{run}_{key}"
                    saved = st.session_state.get(result_key)
                    if saved is not None and "Chronos T5 Tiny" in saved[2]:
                        st.session_state.pop(result_key)
                st.success(
                    "Chronos est disponible dans le cache local. "
                    "Lancez l’évaluation ou la prévision."
                )
    return cache


def _table(result: pd.DataFrame, key: str, *, name: str, label: str) -> None:
    st.download_button(
        label, result.to_csv(index=False).encode("utf-8-sig"), name, "text/csv", key=key
    )


def _evaluation(results: dict[str, ForecastResult], key: str) -> None:
    reference = next(iter(results.values()))
    identifiers = ["Horizon", "Ligne origine", "Ligne cible"]
    if any(
        not r.predictions[identifiers].equals(reference.predictions[identifiers])
        for r in results.values()
    ):
        st.error(
            "Les modèles utilisent des origines différentes. Vérifiez le périmètre de comparaison."
        )
        return
    st.markdown("#### Évaluation sur les mesures de test")
    st.caption(
        f"Début du test · {reference.cutoff} · Pas de temps · {reference.cadence} · "
        f"Origines d’apprentissage · {reference.train_origins} · "
        f"Origines de test · {reference.test_origins}."
    )
    metrics = pd.concat(
        [r.metrics.assign(Méthode=m) for m, r in results.items()], ignore_index=True
    )
    metrics = metrics[["Méthode", *reference.metrics.columns]]
    st.dataframe(metrics, hide_index=True, width="stretch")
    st.caption(
        "MAE et RMSE sont exprimées dans l’unité de la cible. Le biais est la moyenne de "
        "la mesure moins la prévision. La persistance reprend la valeur observée à l’origine."
    )
    horizon = st.selectbox(
        "Horizon affiché (pas)", reference.settings.horizons, key=f"forecast_plot_h_{key}"
    )
    dates = reference.predictions.loc[reference.predictions["Horizon"].eq(horizon)]
    figure = go.Figure()
    x = dates["Date cible"]
    figure.add_scattergl(x=x, y=dates["Mesuré"], mode="lines+markers", name="Mesure")
    if "Persistance" not in results:
        figure.add_scattergl(
            x=x, y=dates["Persistance"], mode="lines", name="Persistance", line={"dash": "dot"}
        )
    parts = []
    for method, result in results.items():
        observed = result.predictions.loc[result.predictions["Horizon"].eq(horizon)]
        figure.add_scattergl(
            x=observed["Date cible"], y=observed["Prévu"], name=method, mode="lines+markers"
        )
        parts.append(result.predictions.assign(Méthode=method))
    figure.update_layout(
        xaxis_title="Date cible (UTC)" if reference.utc else "Date cible",
        yaxis_title=reference.settings.target,
        height=360,
        hovermode="x unified",
    )
    display_plotly(figure, width="stretch", key=f"forecast_chart_{key}")
    rows = pd.concat(parts, ignore_index=True)[["Méthode", *reference.predictions.columns]]
    with st.expander("Prévisions par origine et par horizon"):
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Ligne origine et Ligne cible indiquent les positions dans la source, à partir de zéro."
        )
    a, b = st.columns(2)
    with a:
        _table(
            metrics,
            f"forecast_metrics_csv_{key}",
            name="metriques-previsions.csv",
            label="Télécharger les métriques (CSV)",
        )
    with b:
        _table(
            rows,
            f"forecast_rows_csv_{key}",
            name="previsions-chronologiques.csv",
            label="Télécharger les prévisions de test (CSV)",
        )


def _future(results: dict[str, pd.DataFrame], key: str) -> None:
    st.markdown("#### Prévisions après la dernière observation")
    rows = pd.concat([r.assign(Méthode=m) for m, r in results.items()], ignore_index=True)
    rows = rows[["Méthode", *next(iter(results.values())).columns]]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Les dates cibles suivent la dernière observation du périmètre choisi. "
        "Les erreurs pourront être évaluées lorsque les mesures seront disponibles."
    )
    _table(
        rows,
        f"forecast_future_csv_{key}",
        name="previsions-futures.csv",
        label="Télécharger les prévisions futures (CSV)",
    )


def render_forecast(
    frame: pd.DataFrame, rows: pd.Index, clocks: list[str], source_signature: str, key: str
) -> None:
    targets = [
        c for c in frame.select_dtypes(include="number") if not pd.api.types.is_bool_dtype(frame[c])
    ]
    if not clocks or not targets:
        st.info("La prévision nécessite une colonne de dates et une cible numérique.")
        return
    st.caption(
        "La prévision utilise les valeurs passées d’une seule variable à fréquence régulière. "
        "Un horizon de trois pas vise la troisième observation après l’origine."
    )
    a, b = st.columns(2)
    target = a.selectbox("Variable à prévoir", targets, key=f"forecast_target_{key}")
    time = b.selectbox("Horodatage des prévisions", clocks, key=f"forecast_clock_{key}")
    methods = st.multiselect(
        "Méthodes de prévision",
        list(_METHODS),
        default=["Persistance"],
        key=f"forecast_methods_{key}",
    )
    a, b, c = st.columns(3)
    context = a.number_input(
        "Longueur du contexte (pas)",
        min_value=1,
        value=min(48, max(1, len(rows) // 4)),
        key=f"forecast_context_{key}",
    )
    initial = [h for h in (1, 6, 24) if h <= max(1, len(rows) // 5)]
    text = b.text_input(
        "Horizons de prévision (pas)",
        value=", ".join(map(str, initial)),
        key=f"forecast_horizons_{key}",
    )
    test_pct = c.number_input(
        "Test chronologique (%)", min_value=5, max_value=80, value=20, key=f"forecast_test_{key}"
    )
    st.caption(
        "L’évaluation réserve la période finale au test. Chaque origine utilise le passé "
        "alors disponible. Une date manquante dans la fenêtre écarte cette origine."
    )
    epochs, hidden, seed = 12, 16, 42
    if "Réseau GRU" in methods:
        if find_spec("torch") is None:
            st.info("Pour le GRU sur CPU, activez PyTorch avec `uv sync --extra ui --extra torch`.")
        with st.expander("Paramètres du réseau GRU"):
            a, b = st.columns(2)
            epochs = a.number_input(
                "Époques GRU", min_value=1, value=12, key=f"forecast_epochs_{key}"
            )
            hidden = b.number_input(
                "Unités cachées GRU", min_value=1, value=16, key=f"forecast_hidden_{key}"
            )
    if {"Réseau GRU", "Chronos T5 Tiny"}.intersection(methods):
        seed = st.number_input(
            "Graine aléatoire",
            min_value=0,
            max_value=2**32 - 1,
            value=42,
            key=f"forecast_seed_{key}",
        )
    cache = _chronos_controls(key, seed) if "Chronos T5 Tiny" in methods else ""
    try:
        horizons = _horizons(text)
    except ValueError as exc:
        st.info(str(exc))
        return
    if not methods:
        st.info("Choisissez au moins une méthode de prévision.")
        return
    st.caption(
        "La prévision après la dernière observation utilise toutes les mesures disponibles "
        "dans le périmètre choisi. Le pourcentage de test concerne seulement l’évaluation."
    )
    a, b = st.columns(2)
    evaluate = a.button("Évaluer les prévisions", key=f"forecast_eval_{key}")
    future = b.button("Prévoir après la dernière observation", key=f"forecast_future_{key}")
    settings = {
        name: ForecastSettings(
            target=target,
            time_column=time,
            context_length=context,
            horizons=horizons,
            method=_METHODS[name],
            train_fraction=1 - test_pct / 100,
            hidden_size=hidden,
            epochs=epochs,
            seed=seed,
        )
        for name in methods
    }
    signature = (
        source_signature,
        cache,
        tuple(item.model_dump_json() for item in settings.values()),
    )
    if evaluate or future:
        results, errors = {}, {}
        for name, config in settings.items():
            try:
                with st.spinner(f"Calcul des prévisions · {name}"):
                    model = None
                    if config.method == "foundation":
                        if context > CHRONOS_CONTEXT_LIMIT or max(horizons) > CHRONOS_HORIZON_LIMIT:
                            raise ValueError(
                                f"Chronos accepte un contexte de {CHRONOS_CONTEXT_LIMIT} pas au "
                                f"maximum et des horizons d’au plus {CHRONOS_HORIZON_LIMIT} pas."
                            )
                        model = _chronos(cache, seed)
                    if evaluate:
                        result = evaluate_forecast(frame, config, source_rows=rows, predictor=model)
                    else:
                        from plant_energy_modeler.forecasting import forecast_next

                        result = forecast_next(frame, config, source_rows=rows, predictor=model)
                    results[name] = result
            except (
                PlantEnergyModelerError,
                ValueError,
                RuntimeError,
                OSError,
                ImportError,
                OverflowError,
                np.linalg.LinAlgError,
            ) as exc:
                errors[name] = str(exc)
        run = "test" if evaluate else "future"
        st.session_state[f"forecast_result_{run}_{key}"] = (signature, results, errors)
    for run in ("test", "future"):
        saved = st.session_state.get(f"forecast_result_{run}_{key}")
        if saved is None or saved[0] != signature:
            continue
        for name, error in saved[2].items():
            st.warning(f"{name} · {error}")
        if saved[1]:
            if run == "test":
                _evaluation(saved[1], key)
            else:
                _future(saved[1], key)
