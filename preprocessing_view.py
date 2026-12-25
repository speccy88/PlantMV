# ruff: noqa: RUF001
"""Controls for the saved preprocessing steps and worksheet comparison."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.graph_objects as go

from name_suggestions import available_name, refresh_name
from observation_view import ObservationView
from plant_energy_modeler.correlations import correlation_measurements, pairwise_pearson
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exploration import ObservationGroups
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
    RollingSmooth,
    SelectionTrim,
    outside_limits,
    prepare_exploration,
)
from plant_energy_modeler.workbench import update_observation_groups
from plantmv_ui import st
from smoothing_view import smoothing_controls


def _clock_input(frame: pd.DataFrame, *, key: str | None = None) -> str:
    columns: list[str] = frame.columns.tolist()
    dates = frame.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    return st.selectbox(
        "Horodatage", columns, index=columns.index(dates[0]) if dates else 0, key=key
    )


def _calculation_form(
    frame: pd.DataFrame, numeric: list[str], key: str
) -> PreprocessingStep | None:
    presets = {formula.name: formula for formula in course_calculations(numeric)}
    custom = ["Ratio de deux variables", "Différence de plusieurs variables"]
    choice = st.selectbox("Formule", [*presets, *custom], key=f"formula_choice_{key}")
    base = choice if choice in presets else ("Ratio" if choice == custom[0] else "Différence")
    suggested = available_name(base, frame.columns)
    with st.form(f"calculation_{key}_{choice}"):
        name = st.text_input("Nom de la variable calculée", value=suggested)
        if choice in presets:
            formula = presets[choice]
            st.code(formula.formula, language=None)
            if st.form_submit_button("Ajouter la variable calculée"):
                return CalculatedMeasurement(
                    **{**formula.model_dump(), "name": name.strip() or suggested}
                )
        else:
            if choice == custom[0]:
                reference = st.selectbox("Numérateur", numeric, key="ratio_numerator")
                operands = [
                    st.selectbox(
                        "Dénominateur",
                        numeric,
                        index=min(1, len(numeric) - 1),
                        key="ratio_denominator",
                    )
                ]
            else:
                reference = st.selectbox("Terme initial", numeric, key="difference_base")
                operands = st.multiselect("Termes à soustraire", numeric, key="difference_terms")
            factor = st.number_input("Facteur multiplicatif appliqué au résultat", value=1.0)
            if st.form_submit_button("Ajouter la variable calculée"):
                return CalculatedMeasurement(
                    name=name.strip() or suggested,
                    operation="ratio" if choice == custom[0] else "difference",
                    reference=reference,
                    operands=operands,
                    factor=factor,
                )
    return None


def _trim_preview(
    prepared: PreparedObservations,
    affected: pd.Index,
    masked: list[str],
    key: str,
    variable: str | None = None,
    bounds: tuple[float | None, float | None] = (None, None),
) -> None:
    st.markdown("##### Aperçu du rognage")
    frame, rows = prepared.frame, prepared.rows
    if masked:
        values = frame[masked].iloc[affected]
        affected = affected[values.notna().any(axis=1).to_numpy()]
        count = int(values.count().sum())
        st.caption(f"Cellules renseignées à masquer · {count}")
        st.write(f"Observations concernées · {len(affected)}  ·  Lignes conservées · {len(rows)}")
    else:
        st.write(
            f"Observations présentes · {len(rows)}  ·  À retirer · {len(affected)}  ·  "
            f"À conserver · {len(rows) - len(affected)}"
        )
    choices = masked or frame.select_dtypes(include="number").columns.tolist()
    if variable is None and choices:
        variable = st.selectbox("Variable de l’aperçu", choices, key=key + "_plot")
    if variable is not None:
        label = "Valeurs à masquer" if masked else "Observations à retirer"
        changed = rows.isin(affected)
        if masked:
            changed &= frame[variable].iloc[rows].notna().to_numpy()
        fig = go.Figure()
        for ids, name, color in (
            (rows[~changed], "Conservées", "#5186a6"),
            (rows[changed], label, "#bf472a"),
        ):
            fig.add_scattergl(
                x=ids + 1,
                y=frame[variable].iloc[ids],
                mode="markers",
                name=name,
                marker={"size": 6, "color": color},
            )
        for bound in bounds:
            if bound is not None:
                fig.add_hline(y=bound, line_dash="dash", line_color="#485561")
        fig.update_layout(
            xaxis_title="Observation source",
            yaxis_title=variable,
            height=300,
            margin={"t": 12, "b": 35},
            legend={"orientation": "h"},
        )
        st.plotly_chart(fig, key=key + "_chart", width="stretch")
    if len(affected):
        with st.expander("Données concernées", expanded=True):
            page_size = 200
            pages = (len(affected) + page_size - 1) // page_size
            page = (
                st.selectbox("Page des données concernées", range(1, pages + 1), key=key + "_page")
                if pages > 1
                else 1
            )
            shown = affected[(page - 1) * page_size : page * page_size]
            table = frame.iloc[shown]
            if masked:
                table = table.loc[:, masked]
                st.caption("Seules les valeurs renseignées de ces colonnes seraient masquées.")
            table = table.set_axis(shown + 1)
            st.dataframe(
                table,
                column_config={"_index": "Observation source"},
                hide_index=False,
                width="stretch",
                height=230,
            )


def _fixed_limits(
    prepared: PreparedObservations, numeric: list[str], key: str
) -> list[PreprocessingStep]:
    variable = st.selectbox("Variable", numeric, key=key + "_variable")
    left, right = st.columns(2)
    lower = left.number_input("Limite inférieure", value=None, step=0.1, key=key + "_lower")
    upper = right.number_input("Limite supérieure", value=None, step=0.1, key=key + "_upper")
    cells = st.checkbox("Masquer uniquement les valeurs de cette variable", key=key + "_cells")
    if lower is None and upper is None:
        st.info("Saisissez une limite pour prévisualiser le rognage.")
    elif lower is not None and upper is not None and lower > upper:
        st.warning("La borne inférieure dépasse la borne supérieure.")
    else:
        values = prepared.frame[variable].iloc[prepared.rows]
        affected = prepared.rows[outside_limits(values, lower, upper)]
        _trim_preview(
            prepared, affected, [variable] if cells else [], key, variable, (lower, upper)
        )
    reason = st.text_input("Motif du rognage", key=key + "_reason")
    valid = (lower is not None or upper is not None) and (
        lower is None or upper is None or lower <= upper
    )
    if st.button("Ajouter les bornes fixes", key=key + "_save", disabled=not valid):
        if not reason.strip():
            raise ValueError("Saisissez le motif du rognage.")
        return [
            FixedLimits(
                variable=variable,
                lower=lower,
                upper=upper,
                values_only=cells,
                reason=reason.strip(),
            )
        ]
    return []


def _selected_trims(
    prepared: PreparedObservations, view: ObservationView, *, use_groups: bool
) -> list[PreprocessingStep]:
    numeric = prepared.frame.select_dtypes(include="number").columns.tolist()
    prefix = f"trim_{view.key}_{'groups' if use_groups else 'selection'}"
    origins: list[tuple[str | None, list[int]]]
    if use_groups:
        roster = {group.name: group.rows for group in view.groups.groups}
        if not roster:
            st.info("Enregistrez un groupe à partir de points sélectionnés dans un graphique.")
            return []
        names = st.multiselect("Groupes à rogner", list(roster), key=prefix + "_sources")
        origins = [(name, sorted(roster[name])) for name in names]
        st.caption(
            "Le rognage mémorise toutes les lignes source des groupes choisis, même hors des "
            "filtres d’affichage. Une modification ultérieure du groupe conserve ce rognage."
        )
    else:
        origins = [(None, sorted(view.selection))]
        st.caption(
            "Sélectionnez les observations au lasso ou au rectangle dans un graphique. "
            "Le rognage mémorise cette sélection au moment de son ajout."
        )
    full_rows = "Retirer les lignes entières"
    scope = st.radio(
        "Traitement des observations",
        [full_rows, "Masquer les cellules de certaines variables"],
        horizontal=True,
        key=prefix + "_scope",
    )
    targets: list[str | None] = [None]
    if scope != full_rows:
        targets = list(st.multiselect("Variables à masquer", numeric, key=prefix + "_variables"))
    affected = {row for _, rows in origins for row in rows}
    available = prepared.rows[prepared.rows.isin(affected)]
    st.caption(
        f"Lignes source ciblées · {len(affected)}. "
        f"Encore présentes à cette étape · {len(available)}."
    )
    if affected and targets:
        _trim_preview(prepared, available, [v for v in targets if v is not None], prefix)
    if sum(bool(rows) for _, rows in origins) * len(targets) > 1:
        st.caption("Chaque combinaison de groupe et de variable produit un rognage distinct.")
    reason = st.text_input("Motif du rognage", key=prefix + "_reason")
    submit = st.button(
        "Ajouter le rognage", key=prefix + "_save", disabled=not affected or not targets
    )
    if not submit:
        return []
    if not reason.strip():
        raise ValueError("Saisissez le motif du rognage.")
    return [
        SelectionTrim(rows=rows, variable=target, reason=reason.strip(), source_group=group)
        for group, rows in origins
        if rows
        for target in targets
    ]


def _step_form(
    prepared: PreparedObservations, view: ObservationView, section: str
) -> list[PreprocessingStep]:
    if section == "Lissage":
        smoothing = smoothing_controls(prepared, f"smoothing_{view.key}")
        return [smoothing] if smoothing is not None else []
    if section == "Rognage":
        operations = ["Rognage de la sélection", "Rognage par groupe", "Bornes fixes"]
    else:
        operations = [
            "Variable calculée",
            "Remplacement de valeurs manquantes",
            "Décalage temporel",
        ]
    operation = st.selectbox("Opération", operations, key=f"prep_kind_{view.key}_{section}")
    if operation in {"Rognage de la sélection", "Rognage par groupe"}:
        return _selected_trims(prepared, view, use_groups=operation == "Rognage par groupe")
    frame = prepared.frame
    numeric = frame.select_dtypes(include="number").columns.tolist()
    if not numeric:
        st.info("Cette opération nécessite une colonne numérique.")
        return []
    if operation == "Bornes fixes":
        return _fixed_limits(prepared, numeric, f"limits_{view.key}")
    step = _transform_form(frame, numeric, operation, view.key)
    return [step] if step is not None else []


def _transform_form(
    frame: pd.DataFrame, numeric: list[str], operation: str, key: str
) -> PreprocessingStep | None:
    if operation == "Variable calculée":
        return _calculation_form(frame, numeric, key)
    if operation == "Décalage temporel":
        variable = st.selectbox("Variable", numeric, key=f"shift_variable_{key}")
        suggested = available_name(f"{variable} décalée", frame.columns)
        name_key = f"shift_name_{key}"
        refresh_name(name_key, suggested)
        name = st.text_input("Nom de la série décalée", key=name_key)
        with st.form(f"prep_step_{key}_{operation}"):
            clock = _clock_input(frame)
            minutes = st.number_input("Décalage (min)", value=60, step=1)
            st.caption(
                "Un décalage positif de 60 minutes place à 10 h la mesure de 9 h. "
                "L’horodatage correspondant doit exister dans la série."
            )
            if st.form_submit_button("Ajouter le décalage"):
                return TimeShift(
                    variable=variable,
                    time_column=clock,
                    name=name.strip() or suggested,
                    minutes=minutes,
                )
    elif operation == "Remplacement de valeurs manquantes":
        with st.form(f"prep_step_{key}_{operation}"):
            variable = st.selectbox("Variable", numeric, key="replacement_variable")
            clock = _clock_input(frame)
            method = st.selectbox(
                "Méthode de remplacement",
                ["Interpolation linéaire", "Dernière valeur observée"],
                key="replacement_rule",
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

    return None


def _manage_trims(
    groups: ObservationGroups, key: str
) -> Callable[[ObservationGroups], ObservationGroups] | None:
    rules = {
        step.trim_id: (i, step)
        for i, step in enumerate(groups.steps, start=1)
        if isinstance(step, SelectionTrim | FixedLimits)
    }
    if not rules:
        return None
    st.markdown("##### Rognages enregistrés")

    def label(trim_id: str) -> str:
        ordinal, rule = rules[trim_id]
        state = "actif" if rule.active else "inactif"
        if isinstance(rule, SelectionTrim):
            origin = rule.source_group or "Sélection graphique"
            target = rule.variable or "lignes entières"
        else:
            origin = f"Bornes de {rule.variable}"
            target = rule.variable if rule.values_only else "lignes entières"
        return f"Étape {ordinal} · {state} · {origin} · {target} · {rule.reason}"

    # Streamlit can keep the old closed-select label if a stable ID changes its presentation.
    # Rebuild just this widget when its list changes, carrying its selected rule ID separately.
    labels = {trim_id: label(trim_id) for trim_id in rules}
    revision = hashlib.sha256(repr(list(labels.items())).encode()).hexdigest()[:16]
    saved_key = key + "_selected_rule"
    previous = st.session_state.get(saved_key)
    options = list(labels)
    target_id = st.selectbox(
        "Rognage à modifier",
        options,
        format_func=labels.__getitem__,
        index=options.index(previous) if previous in labels else 0,
        key=f"{key}_rule_{revision}",
    )
    st.session_state[saved_key] = target_id
    _, rule = rules[target_id]
    if isinstance(rule, SelectionTrim):
        st.caption(f"Lignes source mémorisées lors de la création · {len(rule.rows)}.")
    st.caption(
        "La modification recalcule les étapes suivantes dans leur ordre enregistré. "
        "Le tableau des étapes indique les lignes retirées et les valeurs masquées par chacune."
    )
    toggle, remove = st.columns(2)
    if toggle.button(
        "Désactiver le rognage" if rule.active else "Réactiver le rognage",
        key=key + "_toggle_" + target_id,
    ):
        return lambda current: current.set_trim_active(target_id, not rule.active)
    if remove.button("Supprimer ce rognage", key=key + "_remove_" + target_id):
        return lambda current: current.remove_trim(target_id)
    return None


def render_preprocessing(
    root: Path, frame: pd.DataFrame, prepared: PreparedObservations, view: ObservationView
) -> None:
    section = st.radio(
        "Rubrique de prétraitement",
        ["Rognage", "Lissage", "Autres transformations"],
        horizontal=True,
        key=f"prep_section_{view.key}",
    )
    try:
        additions = _step_form(prepared, view, section)
        change = (
            _manage_trims(view.groups, f"prep_manage_{view.key}") if section == "Rognage" else None
        )
        if section == "Autres transformations":
            _lag_diagnostic(prepared.frame, prepared.rows, view.key)

        if view.groups.steps:
            with st.expander("Historique des étapes"):
                st.dataframe(
                    prepared.audit,
                    column_order=[
                        "Étape",
                        "Opération",
                        "Actif",
                        "Observations retirées",
                        "Valeurs masquées",
                        "Groupe source",
                        "Paramètres et motif",
                        "Lignes avant",
                        "Lignes après",
                    ],
                    column_config={"Identifiant du rognage": None},
                    hide_index=True,
                    width="stretch",
                )
                if st.button("Retirer la dernière étape", key=f"prep_undo_{view.key}"):

                    def undo(current: ObservationGroups) -> ObservationGroups:
                        if not current.steps or current.steps[-1] != view.groups.steps[-1]:
                            raise ValueError(
                                "La dernière étape a changé. Vérifiez la nouvelle liste."
                            )
                        return current.model_copy(update={"steps": current.steps[:-1]})

                    change = undo
        if additions:

            def append(current: ObservationGroups) -> ObservationGroups:
                if (
                    any(
                        isinstance(
                            step, ExponentialSmooth | RollingSmooth | FixedLimits | SelectionTrim
                        )
                        for step in additions
                    )
                    and current.steps != view.groups.steps
                ):
                    raise ValueError(
                        "La préparation a changé. Vérifiez l’aperçu actualisé avant "
                        "d’enregistrer l’opération."
                    )
                membership = {g.name: set(g.rows) for g in current.groups}
                for step in additions:
                    if isinstance(step, SelectionTrim) and step.source_group is not None:
                        if membership.get(step.source_group) != set(step.rows):
                            raise ValueError(
                                "Les lignes du groupe ont changé. Vérifiez les effectifs "
                                "puis ajoutez le rognage de nouveau."
                            )
                return current.model_copy(update={"steps": [*current.steps, *additions]})

            change = append
        if change is not None:

            def validate(current: ObservationGroups) -> ObservationGroups:
                proposed = change(current)
                prepare_exploration(frame, proposed.steps)
                return proposed

            update_observation_groups(root, view.key, validate)
            if additions:
                st.session_state[f"prepared_next_{view.key}"] = True
            st.rerun()
    except (PlantEnergyModelerError, OSError, ValueError, KeyError) as exc:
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


def _correlation_chart(frame: pd.DataFrame, columns: list[str], *, key: str) -> None:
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
    st.altair_chart(chart.properties(height=max(200, 22 * len(columns))), width="stretch", key=key)


def render_summary(
    root: Path,
    raw: pd.DataFrame,
    prepared: PreparedObservations,
    view: ObservationView,
    *,
    presentation_id: str | None = None,
) -> None:
    if presentation_id is None:
        st.subheader("Synthèse de l’analyse")
    key = presentation_id or view.key
    with st.form(f"exploration_notes_{key}"):
        notes = st.text_area("Commentaires", value=view.groups.notes)
        if st.form_submit_button("Enregistrer les commentaires"):
            try:
                update_observation_groups(
                    root, view.key, lambda current: current.model_copy(update={"notes": notes})
                )
            except (PlantEnergyModelerError, OSError, ValueError) as exc:
                st.error(str(exc))
            else:
                st.success("Commentaires enregistrés.")
    prepared_measures = correlation_measurements(prepared.frame)
    numeric = prepared_measures.columns.tolist()
    columns = st.multiselect(
        "Variables de la matrice", numeric, default=numeric[:6], key=f"corr_vars_{key}"
    )
    if len(columns) < 2:
        st.info("Sélectionnez au moins deux variables pour comparer les corrélations.")
        return
    if prepared.audit.empty:
        st.markdown("#### Corrélations des données brutes")
        st.caption(
            f"{len(raw):,} lignes source. Pour comparer avec un rognage, choisissez "
            "l’étape correspondante dans « Données à afficher »."
        )
        _correlation_chart(prepared_measures, columns, key=f"summary_raw_{key}")
        return
    left, right = st.columns(2)
    with left:
        st.markdown("#### Corrélations des données brutes")
        st.caption(f"{len(raw):,} lignes avant préparation")
        raw_measures = correlation_measurements(raw)
        original = [column for column in columns if column in raw_measures]
        if len(original) != len(columns):
            st.caption("Les variables calculées figurent dans la matrice de l’étape choisie.")
        if len(original) >= 2:
            _correlation_chart(raw_measures, original, key=f"summary_raw_{key}")
        else:
            st.info("La sélection contient moins de deux variables présentes dans la source brute.")
    with right:
        st.markdown("#### Corrélations à l’étape choisie")
        st.caption(
            f"{len(prepared.rows):,} lignes à l’issue de l’étape {len(prepared.audit)}. "
            "Les deux matrices couvrent les observations avant les filtres d’affichage."
        )
        _correlation_chart(
            prepared_measures.iloc[prepared.rows], columns, key=f"summary_stage_{key}"
        )
