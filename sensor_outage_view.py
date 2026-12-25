# ruff: noqa: RUF001
"""Streamlit controls for a virtual-sensor outage experiment."""

from __future__ import annotations

import json

import pandas as pd
import plotly.express as px

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.preprocessing import PreprocessingStep
from plant_energy_modeler.sensor_outages import (
    METHOD_NAMES,
    OutageSettings,
    evaluate_outages,
    unavailable_outage_inputs,
)
from plantmv_ui import st
from plot_view import display_plotly


def render_sensor_outages(
    frame: pd.DataFrame,
    rows: pd.Index,
    dates: list[str],
    signature: str,
    key: str,
    measured_source: pd.DataFrame | None = None,
    steps: list[PreprocessingStep] | None = None,
) -> None:
    st.markdown("#### Reconstitution d’un capteur en panne")
    st.caption(
        "PlantMV masque la cible pendant des coupures simulées du test chronologique. "
        "Les autres capteurs fournissent leurs mesures au même instant. Choisissez une cible "
        "mesurée et des entrées disponibles même durant sa panne."
    )
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if len(numeric) < 2 or not dates:
        st.info("Choisissez une source avec un horodatage et au moins deux mesures numériques.")
        return
    clock = st.selectbox("Horodatage des capteurs", dates, key=f"outage_time_{key}")
    measures = [name for name in numeric if name != clock]
    original = measured_source if measured_source is not None else frame
    targets = [c for c in measures if c in original]
    if not targets:
        st.info("Ajoutez à la feuille un capteur numérique présent dans la source du projet.")
        return
    target = st.selectbox("Capteur en panne", targets, key=f"outage_target_{key}")
    if steps:
        st.caption(
            "La valeur de référence du capteur provient de la source initiale. "
            "Les masques de la feuille restent appliqués."
        )
    others = [c for c in measures if c != target]
    aliases = st.multiselect(
        "Copies et variables dérivées de la cible à exclure",
        others,
        help="Incluez les copies sous un autre nom, conversions d’unité, sommes, retards et "
        "calculs qui utilisent la cible. Les copies numériques exactes sont aussi vérifiées "
        "sur les données d’apprentissage.",
        key=f"outage_alias_{key}_{target}",
    )
    forbidden = unavailable_outage_inputs(steps or [], [target, *aliases])
    automatic = [c for c in others if c in forbidden and c not in aliases]
    if automatic:
        st.caption(
            "Variables exclues par les étapes de préparation (dépendance à la cible "
            "ou à une observation future) · " + ", ".join(automatic)
        )
    predictors = st.multiselect(
        "Capteurs disponibles pendant la panne",
        [c for c in others if c not in forbidden],
        key=f"outage_x_{key}_{target}",
    )
    methods = st.multiselect(
        "Modèles de reconstitution",
        ["Ridge", "OLS", "PLS", "XGBoost"],
        default=["Ridge"],
        key=f"outage_methods_{key}",
    )
    st.caption("Le maintien de la dernière mesure avant la panne sert de référence à chaque durée.")
    a, b, c = st.columns(3)
    durations = a.text_input("Durées des coupures (pas)", "1, 6, 24", key=f"outage_durations_{key}")
    episodes = b.number_input("Coupures par durée", 1, 100, 8, key=f"outage_count_{key}")
    fraction = c.number_input("Part d’apprentissage (%)", 10, 95, 70, key=f"outage_split_{key}")
    with st.expander("Paramètres de la simulation"):
        seed = st.number_input(
            "Graine de sélection des coupures", 0, 2**31 - 1, 42, key=f"outage_seed_{key}"
        )
        components = (
            st.number_input(
                "Composantes PLS pour la reconstitution",
                1,
                max(1, len(predictors)),
                1,
                key=f"outage_pls_{key}",
            )
            if "PLS" in methods
            else 1
        )
        alpha = (
            st.number_input(
                "Pénalité Ridge pour la reconstitution",
                min_value=0.0001,
                value=1.0,
                key=f"outage_alpha_{key}",
            )
            if "Ridge" in methods
            else 1.0
        )
    try:
        lengths = [int(v.strip()) for v in durations.split(",")]
    except ValueError:
        st.info("Saisissez les durées en pas entiers, séparées par des virgules.")
        return
    if not predictors or not methods:
        st.info("Sélectionnez au moins un capteur disponible et un modèle de reconstitution.")
        return
    try:
        settings = OutageSettings(
            time_column=clock,
            target=target,
            predictors=predictors,
            aliases=aliases,
            methods=[m for m, name in METHOD_NAMES.items() if m != "hold" and name in methods],
            durations=lengths,
            episodes=episodes,
            train_fraction=fraction / 100,
            seed=seed,
            components=components,
            ridge_alpha=alpha,
        )
    except ValueError as exc:
        st.warning(str(exc))
        return
    stamp = (signature, settings.model_dump_json())
    result_key = f"outage_result_{key}"
    if st.button("Évaluer la reconstitution", key=f"outage_run_{key}"):
        st.session_state.pop(result_key, None)
        try:
            with st.spinner("Simulation des coupures et comparaison des modèles…"):
                experiment = frame.copy(deep=False)
                original_values = pd.Series(original[target].array, index=frame.index)
                experiment[target] = original_values.where(frame[target].notna())
                result = evaluate_outages(experiment, settings, source_rows=rows)
        except (PlantEnergyModelerError, ValueError, OSError) as exc:
            st.error(str(exc))
            return
        st.session_state[result_key] = stamp, result
    saved = st.session_state.get(result_key)
    if saved is None or saved[0] != stamp:
        return
    result = saved[1]
    st.markdown("#### Erreurs de reconstitution par durée de panne")
    st.caption(
        f"Début du test · {result.cutoff} · Cadence · {result.cadence} · "
        f"{result.training_rows:,} lignes d’apprentissage complètes. "
        "Chaque méthode est évaluée sur les mêmes coupures."
    )
    st.dataframe(result.metrics, hide_index=True, width="stretch")
    with st.expander("Départs admissibles et erreurs par pas depuis la panne"):
        st.dataframe(result.coverage, hide_index=True, width="stretch")
        st.dataframe(result.by_step, hide_index=True, width="stretch")
    obs = result.observations
    available = obs["Durée (pas)"].unique().tolist()
    duration = st.selectbox(
        "Durée de panne à examiner (pas)",
        available,
        index=len(available) - 1,
        key=f"outage_show_duration_{key}",
    )
    sample = obs.loc[obs["Durée (pas)"] == duration]
    start = st.selectbox(
        "Début de la coupure à examiner",
        sample["Début de panne"].unique(),
        key=f"outage_show_start_{key}",
    )
    sample = sample.loc[sample["Début de panne"] == start]
    chart = px.line(sample, x="Horodatage", y="Estimation", color="Méthode", markers=True)
    actual = sample.drop_duplicates("Horodatage")
    chart.add_scatter(
        x=actual["Horodatage"],
        y=actual["Mesure"],
        mode="lines+markers",
        name="Mesure masquée",
        line={"dash": "dash", "color": "#303B49"},
    )
    chart.update_yaxes(title=target)
    display_plotly(chart, key=f"outage_chart_{key}", width="stretch")
    st.download_button(
        "Télécharger les coupures et les estimations (CSV)",
        obs.assign(Capteur=target).to_csv(index=False).encode("utf-8-sig"),
        "reconstitution-capteur.csv",
        "text/csv",
        key=f"outage_download_{key}",
    )
    parameters = {
        "settings": settings.model_dump(),
        "selection": signature,
        "test_start": str(result.cutoff),
        "cadence": str(result.cadence),
        "training_rows": result.training_rows,
    }
    st.download_button(
        "Télécharger les paramètres de la simulation (JSON)",
        json.dumps(parameters, ensure_ascii=False, indent=2),
        "parametres-coupures.json",
        "application/json",
        key=f"outage_params_{key}",
    )
