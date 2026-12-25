# ruff: noqa: RUF001
"""Multichannel forecasting with the IBM Granite checkpoint and observed process history."""

from __future__ import annotations

import json
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
import plotly.express as px

from forecast_view import _horizons
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.granite_forecast import (
    GRANITE_MODEL_ID,
    GRANITE_REVISION,
    load_granite_channels,
    tune_granite_channels,
)
from plant_energy_modeler.multichannel_forecast import (
    BASE,
    TUNED,
    MultichannelResult,
    MultichannelSettings,
    run_multichannel,
)
from plantmv_ui import st
from plot_view import display_plotly


def _results(result: MultichannelResult, key: str) -> None:
    historical = result.cutoff is not None
    if historical:
        st.markdown("#### Comparaison multicanale sur le test chronologique")
        st.caption(
            f"Début du test · {result.cutoff} · Cadence · {result.cadence} · "
            f"Origines admissibles · {result.used_origins} sur {result.candidate_origins}."
        )
        st.dataframe(result.metrics, hide_index=True, width="stretch")
    else:
        st.markdown("#### Prévisions multicanales après la dernière observation")
        st.dataframe(result.predictions, hide_index=True, width="stretch")
    if result.used_training_windows:
        st.caption(
            f"Décodeur ajusté sur {result.used_training_windows} fenêtres parmi "
            f"{result.available_training_windows} admissibles. Dernière cible "
            f"d’apprentissage · {result.last_training_target}."
        )
    if historical:
        source = result.predictions
        a, b = st.columns(2)
        target = a.selectbox("Cible du graphique", source["Cible"].unique(), key=f"{key}_target")
        step = b.selectbox(
            "Horizon du graphique (pas)", source["Horizon"].unique(), key=f"{key}_step"
        )
        subset = source.loc[source["Cible"].eq(target) & source["Horizon"].eq(step)]
        # Markers preserve gaps in the eligible forecast origins.
        chart = px.scatter(subset, x="Date cible", y="Prévision", color="Méthode")
        actual = subset.drop_duplicates("Date cible")
        chart.add_scattergl(
            x=actual["Date cible"],
            y=actual["Mesure"],
            mode="markers",
            name="Mesure",
            marker={"symbol": "x", "size": 6, "color": "#344554"},
        )
        chart.update_yaxes(title=target)
        display_plotly(chart, width="stretch", key=f"{key}_chart")
    st.download_button(
        "Télécharger les prévisions multicanales (CSV)",
        result.predictions.to_csv(index=False).encode("utf-8-sig"),
        "previsions-multicanales.csv",
        "text/csv",
        key=f"{key}_csv",
    )


def render_multichannel(
    frame: pd.DataFrame, rows: pd.Index, dates: list[str], signature: str, key: str
) -> None:
    st.markdown("#### Prévision multicanale avec Granite TTM R2")
    st.caption(
        "Le modèle utilise les 512 dernières observations consécutives d’une même campagne. "
        "Choisissez des canaux synchronisés et déjà disponibles à la date d’émission. "
        "Le modèle d’origine traite les canaux séparément. L’ajustement du décodeur apprend "
        "à combiner l’historique des cibles et celui des autres capteurs."
    )
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if not dates or len(numeric) < 2:
        st.info("Choisissez une colonne de dates et au moins deux canaux numériques.")
        return
    clock = st.selectbox("Horodatage des canaux", dates, key=f"multi_clock_{key}")
    names = [c for c in numeric if c != clock]
    targets = st.multiselect("Cibles multicanales à prévoir", names, key=f"multi_targets_{key}")
    inputs = st.multiselect(
        "Autres capteurs disponibles à l’origine",
        [c for c in names if c not in targets],
        key=f"multi_inputs_{key}",
    )
    run = st.selectbox(
        "Colonne de campagne",
        [None, *[c for c in frame if c not in [clock, *targets, *inputs]]],
        format_func=lambda c: "Une seule campagne" if c is None else c,
        key=f"multi_run_{key}",
    )
    a, b = st.columns(2)
    text = a.text_input("Horizons multicanaux (pas)", "1, 6, 24", key=f"multi_h_{key}")
    fit_fraction = b.number_input(
        "Apprentissage multicanal (%)", 10, 95, 75, key=f"multi_split_{key}"
    )
    method = st.radio(
        "Modèles multicanaux à évaluer",
        ["Persistance seule", BASE, TUNED],
        horizontal=True,
        key=f"multi_method_{key}",
    )
    if method != "Persistance seule":
        st.caption(
            f"Checkpoint IBM granite-timeseries-ttm-r2 · révision {GRANITE_REVISION[:12]}. "
            "Chaque comparaison inclut la persistance. L’ajustement inclut aussi Granite d’origine."
        )
    if not targets or len(targets) + len(inputs) < 2:
        st.info("Sélectionnez une ou plusieurs cibles et au moins deux canaux au total.")
        return
    cache_dir = None
    output_indices = list(range(len(targets)))
    channels = len(targets) + len(inputs)
    epochs, budget, rate, seed = 2, 32, 0.0001, 42
    if method != "Persistance seule":
        if find_spec("tsfm_public") is None:
            st.info("Activez Granite TTM avec `uv sync --extra ui --extra ttm`.")
        raw_cache = st.text_input(
            "Dossier du cache multicanal (facultatif)", key=f"multi_cache_{key}"
        ).strip()
        cache_dir = Path(raw_cache).expanduser() if raw_cache else None
        if st.button("Télécharger le checkpoint Granite TTM", key=f"multi_fetch_{key}"):
            try:
                with st.spinner("Téléchargement et vérification du checkpoint IBM…"):
                    load_granite_channels(
                        num_channels=channels,
                        target_indices=output_indices,
                        offline=False,
                        cache_dir=cache_dir,
                    )
            except (RuntimeError, ImportError, OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success("Les poids Granite sont disponibles dans le cache local.")
    if method == TUNED:
        a, b, c = st.columns(3)
        epochs = a.number_input(
            "Époques du décodeur multicanal", 1, 10, 2, key=f"multi_epochs_{key}"
        )
        budget = b.number_input(
            "Fenêtres d’ajustement multicanal", 1, 512, 32, key=f"multi_budget_{key}"
        )
        rate = c.number_input(
            "Taux d’apprentissage du décodeur",
            0.000001,
            0.001,
            0.0001,
            format="%.6f",
            key=f"multi_lr_{key}",
        )
        seed = st.number_input("Graine du décodeur", 0, 2**31 - 1, 42, key=f"multi_seed_{key}")
    try:
        settings = MultichannelSettings(
            time_column=clock,
            targets=targets,
            inputs=inputs,
            run_column=run,
            horizons=_horizons(text),
            train_fraction=fit_fraction / 100,
            max_training_windows=budget,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return
    stamp = (signature, settings.model_dump_json(), method, str(cache_dir), epochs, rate, seed)
    a, b = st.columns(2)
    evaluate = a.button("Évaluer sur les observations de test", key=f"multi_test_{key}")
    future = b.button("Prévoir les prochaines observations", key=f"multi_future_{key}")
    if method == TUNED:
        st.caption(
            "L’évaluation ajuste le décodeur avant le test. La prévision future repart du "
            "checkpoint publié et utilise tout l’historique disponible jusqu’à la dernière mesure."
        )
    if evaluate or future:
        phase = "future" if future else "test"
        record = f"multi_{phase}_result_{key}"
        st.session_state.pop(record, None)
        try:
            with st.spinner("Calcul des prévisions multicanales…"):
                base = (
                    load_granite_channels(
                        num_channels=channels,
                        target_indices=output_indices,
                        cache_dir=cache_dir,
                        offline=True,
                        seed=seed,
                    )
                    if method != "Persistance seule"
                    else None
                )

                tune = partial(
                    tune_granite_channels,
                    target_indices=output_indices,
                    cache_dir=cache_dir,
                    seed=seed,
                    epochs=epochs,
                    max_windows=budget,
                    learning_rate=rate,
                )
                result = run_multichannel(
                    frame,
                    settings,
                    source_rows=rows,
                    predictor=base,
                    trainer=tune if method == TUNED else None,
                    future=future,
                )
        except (PlantEnergyModelerError, RuntimeError, ImportError, OSError, ValueError) as exc:
            st.error(str(exc))
        else:
            st.session_state[record] = stamp, result
    for phase in ["test", "future"]:
        saved = st.session_state.get(f"multi_{phase}_result_{key}")
        if saved is not None and saved[0] == stamp:
            result = saved[1]
            _results(result, f"multi_{phase}_{key}")
            parameters = {
                "settings": settings.model_dump(),
                "phase": phase,
                "selection": signature,
                "methods": result.predictions["Méthode"].unique().tolist(),
                "cadence": str(result.cadence),
                "test_start": result.cutoff,
                "evaluated_origins": result.used_origins,
            }
            if method != "Persistance seule":
                parameters.update(checkpoint=GRANITE_MODEL_ID, revision=GRANITE_REVISION)
            if method == TUNED:
                parameters.update(
                    epochs=epochs,
                    learning_rate=rate,
                    seed=seed,
                    used_training_windows=result.used_training_windows,
                    last_training_target=result.last_training_target,
                )
            st.download_button(
                "Télécharger les paramètres multicanaux (JSON)",
                json.dumps(parameters, default=str, ensure_ascii=False, indent=2),
                f"parametres-multicanaux-{phase}.json",
                "application/json",
                key=f"multi_settings_{phase}_{key}",
            )
