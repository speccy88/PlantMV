# ruff: noqa: RUF001
"""Interactive training, validation and diagnosis for exploratory PCA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from analysis_display import AnalysisDisplayStore
from observation_view import (
    ObservationView,
    add_observation_points,
    draw_selectable,
    render_observation_groups,
    set_observation_selection,
)
from pca_score_view import score_color_title, score_color_variable
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import (
    DiagnosticProjection,
    ExploratoryPCA,
    component_validation,
    fit_exercise_pca,
)
from plant_energy_modeler.pca_library import PcaDataKey, PcaDisplay, SavedPCA
from plant_energy_modeler.timebase import display_timestamps
from plot_view import display_plotly


def _numeric_candidates(frame: pd.DataFrame) -> list[str]:
    candidates = []
    for name, column in frame.items():
        if pd.api.types.is_datetime64_any_dtype(column) or pd.api.types.is_bool_dtype(column):
            continue
        if pd.to_numeric(column, errors="coerce").replace([np.inf, -np.inf], np.nan).nunique() > 1:
            candidates.append(str(name))
    return candidates


def _time_axis(frame: pd.DataFrame, key: str) -> tuple[pd.Series, str]:
    names = [name for name, column in frame.items() if not pd.api.types.is_numeric_dtype(column)]
    default = next(
        (
            i
            for i, name in enumerate(names, 1)
            if pd.api.types.is_datetime64_any_dtype(frame[name])
            or str(name).casefold() in {"time", "datetime", "timestamp", "date", "temps"}
        ),
        0,
    )
    name = st.selectbox(
        "Repère des observations",
        [None, *names],
        index=default,
        format_func=lambda x: "Numéro d’observation" if x is None else x,
        key=key,
    )
    if name is not None:
        dates, utc = display_timestamps(frame[name])
        if dates.notna().any():
            label = str(name) + (" (UTC)" if utc else "")
            return pd.Series(dates, name=label), label
        st.warning("Cette colonne ne contient aucun horodatage lisible.")
    return pd.Series(np.arange(1, len(frame) + 1)), "Observation"


def _point_plot(
    x: pd.Series,
    y: pd.Series,
    view: ObservationView,
    key: str,
    x_label: str,
    y_label: str,
    *,
    limit: float | None = None,
    ellipse: tuple[np.ndarray, np.ndarray] | None = None,
    hover_time: pd.Series | None = None,
    heat: pd.Series | None = None,
    heat_title: str = "",
) -> None:
    rows = y.index[y.index.isin(view.visible)]
    points = pd.DataFrame({"x": x.reindex(rows), "y": y.reindex(rows)}, index=rows).dropna()
    points["info"] = (
        "Observation "
        + pd.Series(points.index + 1, index=points.index).astype(str)
        + "<br>"
        + x_label
        + " "
        + points["x"].astype(str)
        + "<br>"
        + y_label
        + " "
        + points["y"].round(4).astype(str)
    )
    if hover_time is not None and pd.api.types.is_datetime64_any_dtype(hover_time):
        timestamps = hover_time.reindex(points.index).astype("string").fillna("indisponible")
        points["info"] += "<br>" + str(hover_time.name) + " " + timestamps
    figure = go.Figure()
    if ellipse is not None:
        figure.add_trace(
            go.Scatter(
                x=ellipse[0],
                y=ellipse[1],
                mode="lines",
                hoverinfo="skip",
                name="Ellipse de référence",
                line={"color": "#617182", "width": 1},
            )
        )
    add_observation_points(
        figure, points, view, name="Sans groupe", heat=heat, heat_title=heat_title
    )
    if limit is not None:
        figure.add_hline(y=limit, line_dash="dash", line_color="#ae4d31")
    figure.update_layout(xaxis_title=x_label, yaxis_title=y_label, height=370)
    draw_selectable(figure, view, key=key)


def _projections(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    reference_rows: pd.Index,
    validation: pd.DataFrame,
    view: ObservationView,
    frame: pd.DataFrame,
    time: pd.Series,
    display: AnalysisDisplayStore | None,
) -> DeltaGenerator:
    scores = projection.scores
    names = scores.columns.tolist()
    if len(names) > 1:
        axis_key = display.series_key if display else view.key
        x_key, y_key = f"diag_axis1_{axis_key}", f"diag_axis2_{axis_key}"
        stored_axes = display.settings.diagnostic_axes if display else None
        desired_x, desired_y = stored_axes or ("CP1", "CP2")
        rank_key, edited_key = f"diag_rank_{axis_key}", f"diag_axes_edited_{axis_key}"
        rank_changed = st.session_state.get(rank_key) != len(names)
        st.session_state[rank_key] = len(names)

        def axes_changed() -> None:
            st.session_state[edited_key] = True

        if rank_changed or st.session_state.get(x_key) not in names:
            st.session_state[x_key] = desired_x if desired_x in names else names[0]
        a, b = st.columns(2)
        first = a.selectbox(
            "Composante horizontale", names, index=None, key=x_key, on_change=axes_changed
        )
        vertical = [n for n in names if n != first]
        if rank_changed or st.session_state.get(y_key) not in vertical:
            st.session_state[y_key] = desired_y if desired_y in vertical else vertical[0]
        second = b.selectbox(
            "Composante verticale", vertical, index=None, key=y_key, on_change=axes_changed
        )
        edited = st.session_state.pop(edited_key, False)
        if display and (edited or stored_axes is None):
            display.save(diagnostic_axes=(first, second))
        indices = [names.index(first), names.index(second)]
        variances = np.array(model.eigenvalues)[indices]
        percentages = 100 * variances / sum(model.eigenvalues)
        xtitle, ytitle = (
            f"{name} ({pct:.1f} %)" for name, pct in zip((first, second), percentages, strict=True)
        )
        reference = scores.loc[scores.index.isin(reference_rows), [first, second]].to_numpy()
        radius = np.sqrt(np.quantile((reference**2 / variances).sum(axis=1), 0.95))
        angles = np.linspace(0, 2 * np.pi, 161)
        ellipse = (
            radius * np.sqrt(variances[0]) * np.cos(angles),
            radius * np.sqrt(variances[1]) * np.sin(angles),
        )
        left, right = st.columns(2)
        with left:
            st.markdown("#### Projection des observations")
            color_column = score_color_variable(frame, display, key="diagnostic_pca")
            heat = (
                pd.to_numeric(frame[color_column].iloc[scores.index], errors="coerce").set_axis(
                    scores.index
                )
                if color_column is not None
                else None
            )
            _point_plot(
                scores[first],
                scores[second],
                view,
                f"advanced_scores_{first}_{second}",
                xtitle,
                ytitle,
                ellipse=ellipse,
                hover_time=time,
                heat=heat,
                heat_title=score_color_title(frame, color_column)
                if color_column is not None
                else "",
            )
            st.caption("L’ellipse couvre environ 95 % des observations de référence sur ces axes.")
            group_editor = st.container()
        with right:
            st.markdown("#### Projection des variables")
            loadings = np.asarray(model.loadings)[:, indices]
            fig = go.Figure(
                go.Scatter(
                    x=loadings[:, 0],
                    y=loadings[:, 1],
                    text=model.variables,
                    mode="markers+text",
                    textposition="top center",
                    hovertemplate=f"%{{text}}<br>{first} %{{x:.6g}}"
                    f"<br>{second} %{{y:.6g}}<extra></extra>",
                )
            )
            fig.update_layout(
                xaxis_title=xtitle,
                yaxis_title=ytitle,
                height=370,
                margin={"l": 40, "r": 40, "t": 30, "b": 30},
            )
            display_plotly(
                fig,
                key=f"advanced_loadings_{view.key}_{first}_{second}",
                numeric_axes=(first, second),
            )
    else:
        st.caption("Retenez deux composantes pour afficher les projections sur un plan.")
        st.dataframe(
            pd.DataFrame(
                {"Variable": model.variables, "Coefficient CP1": np.asarray(model.loadings)[:, 0]}
            ),
            hide_index=True,
        )
        group_editor = st.container()
    st.markdown("#### Variance expliquée et validation par composante")
    chart = go.Figure()
    for name in ("R²", "Q²"):
        chart.add_bar(x=validation["Composantes"], y=validation[name], name=name)
    chart.update_layout(
        height=270,
        barmode="group",
        xaxis={"title": "Nombre de composantes", "dtick": 1},
        yaxis_title="Coefficient cumulé",
        margin={"t": 20, "b": 25},
    )
    display_plotly(chart, key=f"advanced_validation_{view.key}", width="stretch")
    st.caption(
        "R² mesure la variance expliquée dans la référence. Q² mesure la prédiction d’une "
        "variable masquée à partir des autres sur des blocs de lignes tenus à l’écart. "
        "Les blocs suivent l’ordre de la référence. Une valeur négative indique que la "
        "moyenne d’apprentissage prédit mieux. Une valeur absente indique un calcul indéterminé."
    )

    if st.checkbox("Afficher les tableaux du calcul ACP", key=f"diag_tables_{view.key}"):
        st.caption(
            "Le centrage et la réduction utilisent la moyenne et l’écart-type "
            "d’échantillon (n − 1) de la référence."
        )
        reference_data = projection.standardized.loc[reference_rows]
        values = pd.Series(
            model.eigenvalues,
            index=[f"CP{i + 1}" for i in range(len(model.eigenvalues))],
            name="Valeur propre",
        )
        st.markdown("##### Valeurs propres et variance expliquée")
        st.dataframe(
            pd.concat([values, (100 * values / values.sum()).rename("Variance (%)")], axis=1)
        )
        st.markdown("##### Covariances des mesures centrées-réduites de référence")
        st.dataframe(reference_data.cov(), width="stretch")
        st.markdown("##### Vecteurs propres retenus")
        st.dataframe(
            pd.DataFrame(model.loadings, index=model.variables, columns=scores.columns),
            width="stretch",
        )
        displayed = projection.scores.index[projection.scores.index.isin(view.visible)]
        for label, table in [
            ("Mesures centrées-réduites", projection.standardized),
            ("Scores", scores),
        ]:
            st.markdown(f"##### {label}")
            st.dataframe(
                table.loc[displayed].set_axis(displayed + 1).rename_axis("Observation"),
                width="stretch",
            )
    return group_editor


def _indicators(
    projection: DiagnosticProjection,
    ref: pd.Index,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
) -> None:
    data = projection.indicators
    level = st.selectbox(
        "Percentile empirique de la référence", [95, 99], key=f"diag_level_{view.key}"
    )
    limits = data.loc[data.index.isin(ref)].quantile(level / 100)
    left, right = st.columns(2)
    for panel, name in zip((left, right), ("T²", "SPE"), strict=True):
        with panel:
            st.markdown(f"#### Indicateur {name}")
            _point_plot(
                time, data[name], view, f"diag_{name}", xlabel, name, limit=float(limits[name])
            )
            visible = data.loc[data.index.isin(view.visible), name]
            if not visible.empty:
                row = int(visible.idxmax())
                st.button(
                    f"Sélectionner le maximum de {name}",
                    key=f"max_{view.key}_{name}",
                    on_click=set_observation_selection,
                    args=(view.key, (row,)),
                )
                st.caption(
                    f"Maximum visible {visible.loc[row]:.4g} · observation {row + 1} · "
                    f"{xlabel} {time.loc[row]}"
                )
    st.caption(
        f"Les lignes pointillées correspondent au {level}e percentile de chaque indicateur "
        "dans les observations d’apprentissage."
    )
    st.markdown("#### SPE en fonction du T²")
    _point_plot(data["T²"], data["SPE"], view, "diag_combined", "T²", "SPE", hover_time=time)


def _contributions(
    model: ExploratoryPCA,
    proj: DiagnosticProjection,
    frame: pd.DataFrame,
    ref: pd.Index,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
) -> None:
    rows = proj.scores.index
    visible = rows[rows.isin(view.visible)]
    if visible.empty:
        st.info("Aucune observation complète dans les filtres actifs.")
        return
    groups = {
        f"Groupe · {name}": rows
        for name, rows in view.rows_by_group(visible).items()
        if name is not None
    }
    if view.selection:
        groups = {"Sélection active": visible[visible.isin(view.selection)], **groups}
    # Make the SPE example directly inspectable before a first mouse selection.
    extreme = int(proj.indicators.loc[visible, "SPE"].idxmax())
    groups.update(
        {
            "Maximum SPE visible": pd.Index([extreme]),
            "Maximum T² visible": pd.Index([int(proj.indicators.loc[visible, "T²"].idxmax())]),
            "Toutes les observations visibles": visible,
        }
    )
    groups = {k: v for k, v in groups.items() if len(v)}
    left, right = st.columns(2)
    selected = left.selectbox("Profil à examiner", list(groups), key=f"diag_target_{view.key}")
    focus = groups[selected]
    comparison = {
        "Référence du modèle": ref,
        "Autres observations visibles": visible[~visible.isin(focus)],
    }
    comparison.update({k: v for k, v in groups.items() if k != selected})
    comparison = {k: v for k, v in comparison.items() if len(v)}
    compared = right.selectbox(
        "Profil de comparaison", list(comparison), key=f"diag_compare_{view.key}"
    )
    other = comparison[compared]
    metric = st.selectbox(
        "Calcul des contributions",
        ["SPE", "T² signé", "Écart centré-réduit", *proj.scores.columns],
        key=f"diag_contrib_{view.key}",
    )
    if metric == "SPE":
        contributions = proj.spe_contributions
        note = "Chaque barre représente le carré moyen du résidu de la variable."
    elif metric == "T² signé":
        contributions = proj.signed_t2
        note = (
            "Le signe indique le sens de l’écart dans la projection pondérée. Pour une "
            "observation, la somme des carrés des contributions donne son T²."
        )
    elif metric == "Écart centré-réduit":
        contributions = proj.standardized
        note = (
            "Les valeurs sont exprimées en écarts-types par rapport à la référence d’apprentissage."
        )
    else:
        loadings = np.asarray(model.loadings)[:, proj.scores.columns.get_loc(metric)]
        contributions = proj.standardized.mul(loadings, axis="columns")
        note = f"La somme des contributions donne le score moyen sur {metric}."
    means = pd.concat([contributions.loc[focus].mean(), contributions.loc[other].mean()], axis=1)
    means.columns = ["Profil examiné", "Comparaison"]
    means["Différence"] = means.iloc[:, 0] - means.iloc[:, 1]
    means = means.loc[means["Différence"].abs().sort_values(ascending=False).index]
    chart = go.Figure()
    colors = {f"Groupe · {group.name}": group.color for group in view.groups.groups}
    for col, group, indices in [
        ("Profil examiné", selected, focus),
        ("Comparaison", compared, other),
    ]:
        chart.add_bar(
            x=means.index,
            y=means[col],
            name=f"{group} ({len(indices)})",
            marker_color=colors.get(group, "#237495" if col == "Profil examiné" else "#8996a4"),
        )
    chart.update_layout(
        height=385,
        barmode="group",
        xaxis_type="category",
        yaxis_title=metric,
        margin={"t": 20, "b": 55},
    )
    display_plotly(chart, key=f"diag_bars_{view.key}", width="stretch")
    st.caption(note)
    variable = st.selectbox(
        "Mesure à examiner dans la source", means.index.tolist(), key=f"diag_measure_{view.key}"
    )
    values = pd.to_numeric(frame[variable], errors="coerce")
    reference_mean = float(values.iloc[ref].mean())
    _point_plot(time, values, view, "diag_measure", xlabel, variable, limit=reference_mean)
    st.caption(f"La moyenne de référence de {variable} est de {reference_mean:.5g}.")
    with st.expander("Horodatages et mesures du profil examiné"):
        observations = proj.indicators.loc[focus].copy()
        observations.insert(0, f"Mesure ({variable})", values.loc[focus])
        if xlabel != "Observation":
            observations.insert(0, xlabel, time.loc[focus])
        observations.insert(0, "Observation", observations.index + 1)
        st.dataframe(observations, hide_index=True, width="stretch")
    with st.expander("Contributions moyennes par variable"):
        st.dataframe(means.rename_axis("Variable"), width="stretch")


def _choose_snapshot(root: Path, key: str) -> SavedPCA | None:
    files = sorted((root / "exploration" / "acp").glob("*.json"))
    if not files:
        return None
    with st.expander("Bibliothèque des analyses ACP"):
        records = {}
        for path in files:
            try:
                records[path.name] = SavedPCA.model_validate_json(path.read_bytes())
            except (OSError, ValueError) as exc:
                st.warning(f"Lecture de {path.name} impossible ({exc}).")
        if not records:
            return None
        chosen = st.selectbox(
            "Analyse ACP enregistrée",
            sorted(records, key=lambda i: records[i].saved_at, reverse=True),
            format_func=lambda i: f"{records[i].name} · {records[i].saved_at:%Y-%m-%d %H:%M:%S %Z}",
            key=f"diag_saved_{key}",
        )
        if st.button("Rouvrir l’analyse ACP", key=f"diag_restore_{key}"):
            return records[chosen]
    return None


def _save_snapshot(
    root: Path,
    data_key: PcaDataKey,
    view: ObservationView,
    model: ExploratoryPCA,
    validation: pd.DataFrame,
    ref: pd.Index,
    scope: str,
    sheet_display: AnalysisDisplayStore | None,
) -> None:
    with st.expander("Enregistrer l’analyse ACP dans le projet"):
        with st.form(f"diag_save_form_{view.key}"):
            name = st.text_input("Nom de l’analyse ACP", max_chars=150, key=f"diag_name_{view.key}")
            save = st.form_submit_button("Enregistrer l’analyse ACP", key=f"diag_store_{view.key}")
        if save:
            if not name.strip():
                st.error("Saisissez un nom pour enregistrer l’analyse.")
                return
            state = st.session_state
            axis_key = sheet_display.series_key if sheet_display else view.key
            saved_axes = (sheet_display.settings.diagnostic_axes if sheet_display else None) or (
                "CP1",
                "CP2",
            )
            display = PcaDisplay(
                time_column=state.get(f"diag_dates_{view.key}"),
                tab=state.get(f"diag_page_{view.key}", "Projections et validation"),
                x_component=state.get(f"diag_axis1_{axis_key}", saved_axes[0]),
                y_component=state.get(f"diag_axis2_{axis_key}", saved_axes[1]),
                percentile=state.get(f"diag_level_{view.key}", 95),
                show_tables=state.get(f"diag_tables_{view.key}", False),
            )
            try:
                record = SavedPCA(
                    name=name.strip(),
                    source_key=data_key[0],
                    preparation_steps=data_key[1],
                    model=model,
                    reference_rows=ref.tolist(),
                    training_scope=scope,
                    validation_r2=validation["R²"].tolist(),
                    validation_q2=[float(v) if pd.notna(v) else None for v in validation["Q²"]],
                    display=display,
                )
                record.save(root)
            except (OSError, ValueError, PlantEnergyModelerError) as exc:
                st.error(str(exc))
            else:
                st.session_state[f"diag_save_notice_{view.key}"] = record.name
                st.rerun()


def render_advanced_pca(
    root: Path,
    frame: pd.DataFrame,
    included: pd.Index,
    view: ObservationView,
    *,
    data_key: PcaDataKey,
    display: AnalysisDisplayStore | None = None,
) -> None:
    st.subheader("Diagnostics ACP")
    editor = _diagnostics(root, frame, included, view, data_key=data_key, display=display)
    location, beside_scores = editor if editor is not None else (st.container(), False)
    with location:
        render_observation_groups(root, view, beside_scores=beside_scores)


def _diagnostics(
    root: Path,
    frame: pd.DataFrame,
    included: pd.Index,
    view: ObservationView,
    *,
    data_key: PcaDataKey,
    display: AnalysisDisplayStore | None,
) -> tuple[DeltaGenerator, bool] | None:
    series = frame.set_axis(pd.RangeIndex(len(frame)))
    numeric = _numeric_candidates(series)
    if len(numeric) < 2:
        st.info("La source doit contenir au moins deux variables numériques qui varient.")
        return
    default = [
        name for name in numeric if name.casefold() not in {"équipe", "equipe", "team", "xdcalc"}
    ]
    origins = {"Observations incluses": included, "Observations visibles": view.visible}
    if view.selection:
        origins["Sélection active"] = included[
            included.isin(view.selection) & included.isin(view.visible)
        ]
    samples = view.rows_by_group(included[included.isin(view.visible)])
    for group in view.groups.groups:
        origins[f"Groupe · {group.name}"] = samples.get(group.name, included[:0])
    stamp = (root, view.key, data_key)
    cache_key = f"advanced_model_{view.key}"
    record_key = f"diag_restored_state_{view.key}"
    selected = _choose_snapshot(root, view.key)
    if selected is not None:
        try:
            projection, validation, ref = selected.restore(data_key, series.loc[included])
        except (ValueError, PlantEnergyModelerError) as exc:
            st.error(str(exc))
        else:
            st.session_state[cache_key] = (
                stamp,
                selected.model,
                projection,
                validation,
                ref,
                selected.training_scope,
            )
            revision = st.session_state.get(record_key, (None, None, 0))[2] + 1
            st.session_state[record_key] = (stamp, selected, revision)
            settings = selected.display
            for prefix, value in [
                ("diag_dates", settings.time_column),
                ("diag_page", settings.tab),
                ("diag_level", settings.percentile),
                ("diag_tables", settings.show_tables),
            ]:
                st.session_state[f"{prefix}_{view.key}"] = value
            axis_key = display.series_key if display else view.key
            st.session_state[f"diag_axis1_{axis_key}"] = settings.x_component
            st.session_state[f"diag_axis2_{axis_key}"] = settings.y_component
            if display:
                display.save(diagnostic_axes=(settings.x_component, settings.y_component))
            st.success(f"Analyse « {selected.name} » rouverte.")
    if notice := st.session_state.pop(f"diag_save_notice_{view.key}", None):
        st.success(f"Analyse « {notice} » enregistrée dans le projet.")
    previous_stamp, previous, revision = st.session_state.get(record_key, (None, None, 0))
    default_count = 2
    origin_index = 0
    if previous_stamp == stamp and previous is not None:
        default = previous.model.variables
        default_count = len(previous.model.loadings[0])
        origin_label = f"Référence sauvegardée · {previous.name}"
        origins[origin_label] = pd.Index(previous.reference_rows)
        origin_index = list(origins).index(origin_label)
    form_key = f"advanced_fit_{view.key}_{revision}"
    with st.form(form_key):
        variables = st.multiselect(
            "Mesures du modèle ACP", numeric, default=default, key=f"{form_key}_variables"
        )
        left, right = st.columns(2)
        components = left.number_input(
            "Nombre de composantes retenues",
            min_value=1,
            max_value=len(numeric),
            value=default_count,
            step=1,
            key=f"{form_key}_components",
        )
        scope = right.selectbox(
            "Observations d’apprentissage",
            list(origins),
            index=origin_index,
            key=f"{form_key}_scope",
        )
        train = st.form_submit_button("Ajuster le modèle ACP")
    saved = st.session_state.get(cache_key)
    if train or saved is None or saved[0] != stamp:
        training = series.loc[origins[scope], variables]
        try:
            model = fit_exercise_pca(training, variables, int(components))
            projection = model.project(series.loc[included])
            validation = component_validation(training, model)
        except (PlantEnergyModelerError, ValueError) as exc:
            st.error(str(exc))
            st.session_state.pop(cache_key, None)
            return
        ref = projection.scores.index[projection.scores.index.isin(training.index)]
        saved = (stamp, model, projection, validation, ref, scope)
        st.session_state[cache_key] = saved
    _, model, projection, validation, ref, scope = saved
    st.caption(
        f"Référence ajustée sur {model.training_rows:,} observations complètes · {scope}. "
        f"{len(model.variables)} variables · {len(model.loadings[0])} composantes. "
        f"{len(projection.scores):,} observations projetées sur {len(included):,}."
    )
    _save_snapshot(root, data_key, view, model, validation, ref, scope, display)
    with st.expander("Transférer le modèle à la surveillance"):
        payload = model.model_dump_json(indent=2)
        left, right = st.columns(2)
        left.download_button(
            "Télécharger le modèle ACP",
            data=payload,
            file_name="modele-acp.json",
            mime="application/json",
        )
        if right.button("Utiliser pour la surveillance", key=f"diag_monitor_{view.key}"):
            st.session_state["monitor_pending_pca"] = payload
            st.success("Modèle disponible dans Surveillance, sous Modèle de l’analyse.")
    page = st.radio(
        "Graphiques de diagnostic",
        ["Projections et validation", "Indicateurs T² et SPE", "Contributions et mesures"],
        horizontal=True,
        key=f"diag_page_{view.key}",
    )
    try:
        axis, label = _time_axis(series, f"diag_dates_{view.key}")
    except PlantEnergyModelerError as exc:
        st.error(str(exc))
        return
    if page == "Projections et validation":
        editor = _projections(model, projection, ref, validation, view, series, axis, display)
        return editor, projection.scores.shape[1] >= 2
    editor = st.container()
    if page == "Indicateurs T² et SPE":
        _indicators(projection, ref, axis, label, view)
    else:
        _contributions(model, projection, series, ref, axis, label, view)
    return editor, False
