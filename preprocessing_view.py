# ruff: noqa: RUF001
"""Controls for the saved preprocessing steps and worksheet comparison."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from observation_view import ObservationView
from plant_energy_modeler.correlations import correlation_measurements, pairwise_pearson
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exploration_transforms import (
    CalculatedMeasurement,
    FillMissing,
    TimeShift,
    course_calculations,
    lag_correlations,
)
from plant_energy_modeler.preprocessing import (
    ExponentialSmooth,
    FixedLimits,
    PreparedObservations,
    PreprocessingStep,
    SelectionTrim,
    prepare_exploration,
)
from plant_energy_modeler.workbench import load_observation_groups, save_observation_groups


def _clock_input(frame: pd.DataFrame, *, key: str | None = None) -> str:
    columns = frame.columns.tolist()
    dates = frame.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    return st.selectbox(
        "Horodatage", columns, index=columns.index(dates[0]) if dates else 0, key=key
    )


def _calculation_form(numeric: list[str], key: str) -> PreprocessingStep | None:
    presets = {formula.name: formula for formula in course_calculations(numeric)}
    custom = ["Ratio de deux variables", "Différence de plusieurs variables"]
    choice = st.selectbox("Formule", [*presets, *custom], key=f"formula_choice_{key}")
    with st.form(f"calculation_{key}_{choice}"):
        if choice in presets:
            formula = presets[choice]
            st.code(formula.formula, language=None)
            name = st.text_input("Nom de la variable calculée", value=formula.name)
            if st.form_submit_button("Ajouter la variable calculée"):
                return CalculatedMeasurement(**{**formula.model_dump(), "name": name.strip()})
        else:
            name = st.text_input("Nom de la variable calculée")
            if choice == custom[0]:
                reference = st.selectbox("Numérateur", numeric)
                operands = [st.selectbox("Dénominateur", numeric, index=min(1, len(numeric) - 1))]
            else:
                reference = st.selectbox("Terme initial", numeric)
                operands = st.multiselect("Termes à soustraire", numeric)
            factor = st.number_input("Facteur multiplicatif appliqué au résultat", value=1.0)
            if st.form_submit_button("Ajouter la variable calculée"):
                return CalculatedMeasurement(
                    name=name.strip(),
                    operation="ratio" if choice == custom[0] else "difference",
                    reference=reference,
                    operands=operands,
                    factor=factor,
                )
    return None


def _step_form(frame: pd.DataFrame, view: ObservationView) -> PreprocessingStep | None:
    operations = [
        "Rognage de la sélection",
        "Bornes fixes",
        "Lissage EWMA",
        "Variable calculée",
        "Remplacement de valeurs manquantes",
        "Décalage temporel",
    ]
    operation = st.selectbox("Opération", operations, key=f"prep_kind_{view.key}")
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if operation != operations[0] and not numeric:
        st.info("Cette opération nécessite une colonne numérique.")
        return None
    if operation == "Variable calculée":
        return _calculation_form(numeric, view.key)
    with st.form(f"prep_step_{view.key}_{operation}"):
        if operation == operations[0]:
            st.caption(f"{len(view.selection):,} lignes sélectionnées dans les graphiques")
            target = st.selectbox(
                "Appliquer le rognage à",
                [None, *numeric],
                format_func=lambda column: (
                    "Observations entières" if column is None else str(column)
                ),
            )
            reason = st.text_input("Motif du rognage")
            submitted = st.form_submit_button("Ajouter le rognage", disabled=not view.selection)
            return (
                SelectionTrim(rows=sorted(view.selection), variable=target, reason=reason.strip())
                if submitted
                else None
            )
        variable = st.selectbox("Variable", numeric)
        if operation == operations[1]:
            left, right = st.columns(2)
            lower = left.number_input("Limite inférieure", value=None, step=0.1)
            upper = right.number_input("Limite supérieure", value=None, step=0.1)
            reason = st.text_input("Motif du rognage")
            values_only = st.checkbox("Masquer uniquement les valeurs de cette variable")
            if st.form_submit_button("Ajouter les bornes fixes"):
                return FixedLimits(
                    variable=variable,
                    lower=lower,
                    upper=upper,
                    values_only=values_only,
                    reason=reason.strip(),
                )
        elif operation == "Remplacement de valeurs manquantes":
            clock = _clock_input(frame)
            method = st.selectbox(
                "Méthode de remplacement", ["Interpolation linéaire", "Dernière valeur observée"]
            )
            gap = st.number_input("Écart maximal entre mesures (min)", min_value=0.01, value=60.0)
            st.caption(
                "L’interpolation exige deux mesures encadrantes dans le délai choisi. "
                "Le report utilise la dernière observation connue dans ce délai."
            )
            if st.form_submit_button("Appliquer le remplacement"):
                return FillMissing(
                    variable=variable,
                    time_column=clock,
                    method="linear" if method == "Interpolation linéaire" else "previous",
                    max_gap_minutes=gap,
                )
        elif operation == "Décalage temporel":
            clock = _clock_input(frame)
            minutes = st.number_input("Décalage (min)", value=60, step=1)
            name = st.text_input("Nom de la série décalée", value=f"{variable} décalée")
            st.caption(
                "Un décalage positif de 60 minutes place à 10 h la mesure de 9 h. "
                "L’horodatage correspondant doit exister dans la série."
            )
            if st.form_submit_button("Ajouter le décalage"):
                return TimeShift(
                    variable=variable, time_column=clock, name=name.strip(), minutes=minutes
                )
        else:
            clock = _clock_input(frame)
            left, right = st.columns(2)
            window = left.number_input("Fenêtre glissante (observations)", min_value=1, value=120)
            weight = right.number_input(
                "Poids de la dernière valeur",
                min_value=0.0001,
                max_value=1.0,
                value=0.01,
                step=0.01,
                format="%.4f",
            )
            if st.form_submit_button("Ajouter le lissage"):
                return ExponentialSmooth(
                    variable=variable, time_column=clock, window=window, alpha=weight
                )
    return None


def render_preprocessing(
    root: Path, frame: pd.DataFrame, prepared: PreparedObservations, view: ObservationView
) -> None:
    with st.expander("Étapes de prétraitement"):
        if not prepared.audit.empty:
            st.dataframe(prepared.audit, hide_index=True, width="stretch")
        try:
            if view.groups.steps and st.button(
                "Retirer la dernière étape", key=f"prep_undo_{view.key}"
            ):
                current = load_observation_groups(root, view.key)
                save_observation_groups(
                    root, view.key, current.model_copy(update={"steps": current.steps[:-1]})
                )
                st.rerun()
            step = _step_form(prepared.frame, view)
            if step is not None:
                current = load_observation_groups(root, view.key)
                steps = [*current.steps, step]
                prepare_exploration(frame, steps)
                save_observation_groups(root, view.key, current.model_copy(update={"steps": steps}))
                st.session_state[f"prepared_next_{view.key}"] = True
                st.rerun()
            _lag_diagnostic(prepared.frame, prepared.rows, view.key)
        except (PlantEnergyModelerError, ValueError, KeyError) as exc:
            st.error(str(exc))


def _lag_diagnostic(frame: pd.DataFrame, rows: pd.Index, key: str) -> None:
    if not st.checkbox("Analyser les corrélations par décalage temporel", key=f"lag_show_{key}"):
        return
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if len(numeric) < 2:
        st.info("Deux variables numériques sont nécessaires.")
        return
    clock = _clock_input(frame, key=f"lag_clock_{key}")
    left, right = st.columns(2)
    reference = left.selectbox("Variable de référence au temps t", numeric, key=f"lag_ref_{key}")
    variable = right.selectbox("Variable à décaler", numeric, index=1, key=f"lag_var_{key}")
    step = left.number_input("Pas du décalage (min)", min_value=1, value=60, key=f"lag_step_{key}")
    count = right.number_input(
        "Nombre de pas de chaque côté de zéro",
        min_value=1,
        max_value=100,
        value=8,
        key=f"lag_n_{key}",
    )
    curve = lag_correlations(
        frame, rows, clock, reference, variable, range(-step * count, step * count + 1, step)
    )
    st.caption(
        "À chaque décalage d, la corrélation utilise les paires mesurées aux instants t et t − d."
    )
    line = (
        alt.Chart(curve)
        .mark_line(point=True)
        .encode(
            x=alt.X("Décalage (min):Q"),
            y=alt.Y("r de Pearson:Q", scale=alt.Scale(domain=[-1, 1])),
            tooltip=["Décalage (min):Q", alt.Tooltip("r de Pearson:Q", format=".3f"), "Paires:Q"],
        )
    )
    st.altair_chart(line, width="stretch")
    st.dataframe(curve, hide_index=True, width="stretch")


def _correlation_chart(frame: pd.DataFrame, columns: list[str]) -> None:
    matrix = pairwise_pearson(frame[columns])
    data = (
        matrix.coefficients.rename_axis(index="ligne", columns="colonne")
        .stack(future_stack=True)
        .rename("r")
        .reset_index()
    )
    data["paires"] = matrix.counts.to_numpy().ravel()
    chart = (
        alt.Chart(data)
        .mark_rect()
        .encode(
            x=alt.X("colonne:N", title=None, sort=columns, axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("ligne:N", title=None, sort=columns),
            color=alt.Color(
                "r:Q",
                title="r de Pearson",
                scale=alt.Scale(domain=[-1, 0, 1], range=["#2166ac", "#ffffff", "#b2182b"]),
            ),
            tooltip=[
                "ligne:N",
                "colonne:N",
                alt.Tooltip("r:Q", format=".3f"),
                alt.Tooltip("paires:Q", title="Paires valides"),
            ],
        )
    )
    st.altair_chart(chart.properties(height=max(200, 22 * len(columns))), width="stretch")


def render_summary(
    root: Path, raw: pd.DataFrame, prepared: PreparedObservations, view: ObservationView
) -> None:
    st.subheader("Synthèse de l’analyse")
    with st.form(f"exploration_notes_{view.key}"):
        notes = st.text_area("Commentaires", value=view.groups.notes)
        if st.form_submit_button("Enregistrer les commentaires"):
            try:
                current = load_observation_groups(root, view.key)
                save_observation_groups(root, view.key, current.model_copy(update={"notes": notes}))
            except PlantEnergyModelerError as exc:
                st.error(str(exc))
            else:
                st.success("Commentaires enregistrés.")
    prepared_measures = correlation_measurements(prepared.frame)
    numeric = prepared_measures.columns.tolist()
    columns = st.multiselect(
        "Variables de la matrice", numeric, default=numeric[:6], key=f"corr_vars_{view.key}"
    )
    if len(columns) < 2:
        st.info("Sélectionnez au moins deux variables pour comparer les corrélations.")
        return
    left, right = st.columns(2)
    with left:
        st.markdown("#### Corrélations des données brutes")
        st.caption(f"{len(raw):,} lignes avant préparation")
        raw_measures = correlation_measurements(raw)
        original = [column for column in columns if column in raw_measures]
        if len(original) != len(columns):
            st.caption("Les variables calculées figurent dans la matrice des données préparées.")
        if len(original) >= 2:
            _correlation_chart(raw_measures, original)
        else:
            st.info("La sélection contient moins de deux variables présentes dans la source brute.")
    with right:
        st.markdown("#### Corrélations des données préparées")
        st.caption(f"{len(prepared.rows):,} lignes après préparation")
        _correlation_chart(prepared_measures.iloc[prepared.rows], columns)
