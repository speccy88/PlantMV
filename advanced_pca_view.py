# ruff: noqa: RUF001
"""Interactive training, validation and diagnosis for exploratory PCA."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import get_args

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit.delta_generator import DeltaGenerator

from analysis_display import AnalysisDisplayStore
from name_suggestions import available_name, refresh_name
from observation_view import (
    ObservationView,
    add_observation_points,
    draw_selectable,
    render_observation_groups,
)
from pca_archive_view import render_investigation_library, render_investigation_record
from pca_geometry_view import (
    component_display_names,
    render_biplot,
    render_component_summary,
    render_validation,
    variable_projection,
)
from pca_investigation_view import render_contributions as _contributions
from pca_score_view import score_color_title, score_color_variable
from pca_threshold_view import NO_VALIDATION, TRAINING, extend_sample_origins
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import (
    DiagnosticProjection,
    ExploratoryPCA,
    component_validation,
    fit_exercise_pca,
)
from plant_energy_modeler.pca_geometry import ProjectionPlane, projection_plane
from plant_energy_modeler.pca_library import DiagnosticPage, PcaDataKey, PcaDisplay, SavedPCA
from plant_energy_modeler.pca_thresholds import PcaProtocol, assessment_protocol
from plant_energy_modeler.timebase import display_timestamps
from plantmv_ui import st
from plot_view import collect_report_view, diagnostic_table, display_plotly
from sheet_help_content import PANEL_HELP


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
            or str(name).casefold()
            in {"time", "datetime", "timestamp", "date", "temps", "horodatage"}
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


@dataclass(frozen=True)
class ProjectionSettings:
    axes: tuple[str, str]
    titles: tuple[str, str]
    ellipse: tuple[np.ndarray, np.ndarray]
    plane: ProjectionPlane
    threshold: float


def projection_settings(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    reference_rows: pd.Index,
    view: ObservationView,
    display: AnalysisDisplayStore | None,
    *,
    show_quality_tables: bool = False,
) -> ProjectionSettings:
    scores = projection.scores
    names = scores.columns.tolist()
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
    annotations = component_display_names(model, display)
    xtitle, ytitle = (
        f"{annotations.get(name, name)} ({pct:.1f} %)"
        for name, pct in zip((first, second), percentages, strict=True)
    )
    reference = scores.loc[scores.index.isin(reference_rows), [first, second]].to_numpy()
    radius = np.sqrt(np.quantile((reference**2 / variances).sum(axis=1), 0.95))
    angles = np.linspace(0, 2 * np.pi, 161)
    ellipse = (
        radius * np.sqrt(variances[0]) * np.cos(angles),
        radius * np.sqrt(variances[1]) * np.sin(angles),
    )
    plane = projection_plane(model, projection, reference_rows, (first, second))
    with st.expander("Qualité de représentation dans le plan"):
        threshold = st.slider(
            "Cos² minimal affiché",
            0.0,
            1.0,
            display.settings.pca_plane_quality if display else 0.0,
            step=0.05,
            key=f"pca_plane_threshold_{axis_key}",
        )
        if display and display.settings.pca_plane_quality != threshold:
            display.save(pca_plane_quality=threshold)
        st.caption(
            "Le cos² exprime la fraction de la distance au centre (observation) ou de la "
            "variance (variable) représentée par ces axes. Un point mal représenté peut "
            "sembler proche d’un autre dans ce plan. Le filtre agit sur les projections."
        )
        if show_quality_tables:
            diagnostic_table(
                plane.variable_contributions.add_prefix("Contribution (%) · ")
                .assign(**{"Cos² dans le plan": plane.variable_quality})
                .rename_axis("Variable"),
                width="stretch",
            )
            shown = scores.index[scores.index.isin(view.visible)]
            details = plane.reference_contributions.reindex(shown).add_prefix("Contribution (%) · ")
            details["Cos² dans le plan"] = plane.observation_quality.loc[shown]
            diagnostic_table(
                details.set_axis(shown + 1).rename_axis("Observation"), width="stretch"
            )
            st.caption(
                "Seules les observations d’apprentissage contribuent à la construction des axes."
            )
    return ProjectionSettings((first, second), (xtitle, ytitle), ellipse, plane, threshold)


def render_scores(
    projection: DiagnosticProjection,
    settings: ProjectionSettings,
    frame: pd.DataFrame,
    time: pd.Series,
    view: ObservationView,
    color_column: str | None,
) -> None:
    scores = projection.scores
    first, second = settings.axes
    xtitle, ytitle = settings.titles
    plane, threshold, ellipse = settings.plane, settings.threshold, settings.ellipse
    keep = plane.observation_quality.ge(threshold) | (
        (threshold == 0) & plane.observation_quality.isna()
    )
    heat = (
        pd.to_numeric(frame[color_column].iloc[scores.index], errors="coerce").set_axis(
            scores.index
        )
        if color_column is not None
        else None
    )
    _point_plot(
        scores.loc[keep, first],
        scores.loc[keep, second],
        view,
        f"advanced_scores_{first}_{second}",
        xtitle,
        ytitle,
        ellipse=ellipse,
        hover_time=time,
        heat=heat,
        heat_title=score_color_title(frame, color_column) if color_column is not None else "",
    )
    st.caption("L’ellipse couvre environ 95 % des observations de référence sur ces axes.")


def render_variance(validation: pd.DataFrame, key: str) -> None:
    chart = go.Figure()
    for name, color in (("R²", "#2247ac"), ("Q²", "#739def")):
        chart.add_bar(
            x=[f"CP {rank}" for rank in validation["Composantes"]],
            y=(100 * validation[name]).tolist(),
            name=name,
            marker_color=color,
            hovertemplate="%{x} · %{y:.2f} %<extra>" + name + "</extra>",
        )
    chart.update_layout(
        height=270,
        barmode="group",
        xaxis_title="Composantes retenues",
        yaxis={"title": "Coefficient cumulé (%)", "rangemode": "tozero"},
        margin={"t": 20, "b": 25},
    )
    display_plotly(chart, key=f"advanced_validation_{key}", width="stretch")
    st.caption(
        "R² mesure la variance expliquée dans la référence. Q² mesure la prédiction d’une "
        "variable masquée à partir des autres sur des blocs de lignes tenus à l’écart. "
        "Les blocs suivent l’ordre de la référence. Une valeur négative indique que la "
        "moyenne d’apprentissage prédit mieux. Une valeur absente indique un calcul indéterminé."
    )


PCA_TABLE_LABELS = {
    "pca_eigenvalues": "Valeurs propres et variance expliquée",
    "pca_covariance": "Covariances des mesures centrées-réduites de référence",
    "pca_eigenvectors": "Vecteurs propres retenus",
    "pca_standardized": "Mesures centrées-réduites",
    "pca_score_table": "Tableau des scores",
}


def render_calculation_tables(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    reference_rows: pd.Index,
    view: ObservationView,
    *,
    kind: str | None = None,
) -> None:
    scores = projection.scores
    st.caption(
        "Le centrage et la réduction utilisent la moyenne et l’écart-type "
        "d’échantillon (n − 1) de la référence."
    )
    selected = PCA_TABLE_LABELS.keys() if kind is None else (kind,)
    for key in selected:
        if kind is None:
            heading = "Scores" if key == "pca_score_table" else PCA_TABLE_LABELS[key]
            st.markdown(f"##### {heading}")
        if key == "pca_eigenvalues":
            values = pd.Series(
                model.eigenvalues,
                index=[f"CP{i + 1}" for i in range(len(model.eigenvalues))],
                name="Valeur propre",
            )
            table = pd.concat(
                [values, (100 * values / values.sum()).rename("Variance (%)")], axis=1
            )
        elif key == "pca_covariance":
            table = projection.standardized.loc[reference_rows].cov()
        elif key == "pca_eigenvectors":
            table = pd.DataFrame(model.loadings, index=model.variables, columns=scores.columns)
        elif key in {"pca_standardized", "pca_score_table"}:
            displayed = scores.index[scores.index.isin(view.visible)]
            data = projection.standardized if key == "pca_standardized" else scores
            table = data.loc[displayed].set_axis(displayed + 1).rename_axis("Observation")
        else:
            raise ValueError(f"Tableau ACP inconnu ({key}).")
        diagnostic_table(table, width="stretch")


def _projections(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    reference_rows: pd.Index,
    validation: pd.DataFrame,
    view: ObservationView,
    frame: pd.DataFrame,
    time: pd.Series,
    display: AnalysisDisplayStore | None,
    validation_rows: pd.Index | None = None,
) -> DeltaGenerator:
    scores = projection.scores
    if scores.shape[1] > 1:
        settings = projection_settings(
            model, projection, reference_rows, view, display, show_quality_tables=True
        )
        left, right = st.columns(2)
        with left:
            st.markdown("#### Projection des observations (scores)", help=PANEL_HELP["pca_scores"])
            color_column = score_color_variable(frame, display, key="diagnostic_pca")
            render_scores(projection, settings, frame, time, view, color_column)
            group_editor = st.container()
        with right:
            st.markdown("#### Projection des variables (loadings)", help=PANEL_HELP["pca_loadings"])
            variable_projection(
                model, settings.plane, settings.axes, settings.titles, settings.threshold, view.key
            )
        if st.checkbox(
            "Afficher le biplot",
            key=f"pca_biplot_enabled_{display.series_key if display else view.key}",
        ):
            st.markdown("#### Biplot des observations et des variables")
            render_biplot(
                model, projection, settings.plane, settings.axes, settings.threshold, view, frame
            )
    else:
        st.caption("Retenez deux composantes pour afficher les projections sur un plan.")
        diagnostic_table(
            pd.DataFrame(
                {"Variable": model.variables, "Coefficient CP1": np.asarray(model.loadings)[:, 0]}
            ),
            hide_index=True,
        )
        group_editor = st.container()
    st.markdown("#### Résumé du modèle ACP (R² et Q²)", help=PANEL_HELP["pca_variance"])
    render_variance(validation, view.key)
    from association_view import render_coverage

    render_coverage(model, frame, reference_rows, validation_rows, view.key)
    if st.checkbox("Examiner une composante", key=f"pca_summary_enabled_{view.key}"):
        render_component_summary(model, projection, reference_rows, time, view, display)
    if st.checkbox("Examiner la validation du modèle", key=f"pca_validation_enabled_{view.key}"):
        render_validation(model, projection, reference_rows, validation_rows, frame, time, view.key)
    if st.checkbox("Afficher les tableaux du calcul ACP", key=f"diag_tables_{view.key}"):
        render_calculation_tables(model, projection, reference_rows, view)
    return group_editor


def _choose_snapshot(root: Path, key: str) -> tuple[SavedPCA | None, list[str]]:
    files = sorted((root / "exploration" / "acp").glob("*.json"))
    if not files:
        return None, []
    records = {}
    with st.expander("Bibliothèque des analyses ACP"):
        for path in files:
            try:
                records[path.name] = SavedPCA.model_validate_json(path.read_bytes())
            except (OSError, ValueError) as exc:
                st.warning(f"Lecture de {path.name} impossible ({exc}).")
        if not records:
            return None, []
        names = [record.name for record in records.values()]
        chosen = st.selectbox(
            "Analyse ACP enregistrée",
            sorted(records, key=lambda i: records[i].saved_at, reverse=True),
            format_func=lambda i: f"{records[i].name} · {records[i].saved_at:%Y-%m-%d %H:%M:%S %Z}",
            key=f"diag_saved_{key}",
        )
        if st.button("Rouvrir l’analyse ACP", key=f"diag_restore_{key}"):
            return records[chosen], names
    return None, names


def _save_snapshot(
    root: Path,
    data_key: PcaDataKey,
    view: ObservationView,
    model: ExploratoryPCA,
    validation: pd.DataFrame,
    ref: pd.Index,
    scope: str,
    sheet_display: AnalysisDisplayStore | None,
    protocol: PcaProtocol,
    saved_names: list[str],
) -> None:
    suggestion = available_name("ACP", saved_names, numbered=True)
    name_key = f"diag_name_{view.key}"
    refresh_name(name_key, suggestion)
    with st.expander("Enregistrer l’analyse ACP dans le projet"):
        st.caption(
            "Cet enregistrement conserve le modèle dans l’analyse active. "
            "Pour isoler vos groupes, ouvrez Analyses du projet → Nouvelle analyse."
        )
        with st.form(f"diag_save_form_{view.key}"):
            name = st.text_input("Nom de l’analyse ACP", max_chars=150, key=name_key)
            save = st.form_submit_button("Enregistrer l’analyse ACP", key=f"diag_store_{view.key}")
        if save:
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
                percentile=protocol.percentile,
                show_tables=state.get(f"diag_tables_{view.key}", False),
            )
            try:
                record = SavedPCA(
                    name=name.strip() or suggestion,
                    source_key=data_key[0],
                    preparation_steps=data_key[1],
                    model=model,
                    reference_rows=ref.tolist(),
                    training_scope=scope,
                    protocol=protocol,
                    validation_r2=validation["R²"].tolist(),
                    validation_q2=[float(v) if pd.notna(v) else None for v in validation["Q²"]],
                    display=display,
                )
                record.save(root)
            except (OSError, ValueError, PlantEnergyModelerError) as exc:
                st.error(str(exc))
            else:
                st.session_state.pop(name_key, None)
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
    source_label: str = "",
) -> None:
    st.subheader("Diagnostics ACP")
    render_investigation_library(root, view.key)
    with collect_report_view() as report_view:
        editor = _diagnostics(
            root,
            frame,
            included,
            view,
            data_key=data_key,
            display=display,
            source_label=source_label,
        )
    location, beside_scores = editor if editor is not None else (st.container(), False)
    with location:
        render_observation_groups(root, view, beside_scores=beside_scores)
    page = st.session_state.get(f"diag_page_{view.key}", "Projections et validation")
    methods = {
        "Projections et validation": "METHODES_PROJECTION_ACP.md",
        "Indicateurs T² et SPE": "METHODES_SEUILS_ACP.md",
        "Contributions et mesures": "ACP_CONTRIBUTIONS_RECONSTRUCTION.md",
        "Inspecteur d’observations": "ACP_CONTRIBUTIONS_RECONSTRUCTION.md",
        "Reconstruction des mesures": "ACP_CONTRIBUTIONS_RECONSTRUCTION.md",
        "Groupes et régimes": "METHODES_GROUPES_REGIMES.md",
        "Épisodes et dérives": "EPISODES_ET_DERIVES_ACP.md",
    }
    if page in methods:
        help_panel = st.expander("Méthode, hypothèses et limites", on_change="rerun")
        if help_panel.open:
            from training_view import _show_training_text

            with help_panel:
                document = Path(__file__).parent / "docs" / methods[page]
                _show_training_text(document.read_text(encoding="utf-8"))
    if (
        (report_view.figures or report_view.tables)
        and editor is not None
        and page != "Rapport d’investigation"
    ):
        from pca_archive_view import render_attach_figures

        render_attach_figures(view.key, data_key, page, report_view)


@dataclass(frozen=True)
class SheetPCA:
    model_key: str
    workspace: Path
    data_key: PcaDataKey
    source_label: str
    model: ExploratoryPCA
    projection: DiagnosticProjection
    reference: pd.Index
    validation: pd.DataFrame
    protocol: PcaProtocol
    scope: str
    origins: dict[str, pd.Index]
    frame: pd.DataFrame
    time: pd.Series
    time_label: str


def prepare_sheet_pca(
    root: Path,
    frame: pd.DataFrame,
    included: pd.Index,
    view: ObservationView,
    *,
    data_key: PcaDataKey,
    display: AnalysisDisplayStore | None,
    source_label: str = "",
    model_key: str | None = None,
) -> SheetPCA | None:
    if model_key is not None:
        view = replace(
            view, key=model_key, selection_scope=view.selection_key, model_scope=model_key
        )
    series = frame.set_axis(pd.RangeIndex(len(frame)))
    numeric = _numeric_candidates(series)
    if display is not None:
        from plant_energy_modeler.study import QUANTITATIVE, load_dictionary, source_folder

        roles = load_dictionary(source_folder(root, display.observation_key)).tags
        numeric = [c for c in numeric if c not in roles or roles[c].role in QUANTITATIVE]
        if roles:
            series.attrs["plantmv_units"] = {
                **series.attrs.get("plantmv_units", {}),
                **{c: tag.unit for c, tag in roles.items() if tag.unit},
            }
    if len(numeric) < 2:
        st.info("La source doit contenir au moins deux variables numériques qui varient.")
        return
    stored_variables = display.settings.pca_variables if display else None
    preferred = (
        st.session_state.pop(f"diag_origin_variables_{view.key}", None) or stored_variables or []
    )
    preferred = [v for v in preferred if v in numeric]
    default = preferred if len(preferred) >= 2 else numeric
    origins = {
        "Observations incluses": included,
        "Observations visibles": included.intersection(view.visible),
    }
    if view.selection:
        origins["Sélection active"] = included[included.isin(view.selection)]
    for group in view.groups.groups:
        origins[f"Groupe · {group.name}"] = included[included.isin(group.rows)]
    stamp = (root, view.key, data_key)
    protocol_key = f"diag_protocol_{view.key}"
    extend_sample_origins(series, included, origins, view.key, stamp)
    cache_key = f"advanced_model_{view.key}"
    record_key = f"diag_restored_state_{view.key}"
    selected, saved_names = _choose_snapshot(root, view.key)
    if selected is not None:
        try:
            projection, validation, ref = selected.restore(data_key, series.loc[included])
            restored_protocol = selected.protocol or assessment_protocol(
                projection.indicators,
                ref,
                ref,
                included[:0],
                included,
                calibration_scope=selected.training_scope,
                validation_scope=NO_VALIDATION,
                analysis_scope="Observations incluses",
                same_calibration=True,
                percentile=selected.display.percentile,
            )
        except (ValueError, PlantEnergyModelerError) as exc:
            st.error(str(exc))
        else:
            st.session_state[protocol_key] = restored_protocol
            for setting in ("diag_method", "diag_custom_level", "diag_manual"):
                for widget in list(st.session_state):
                    if widget.startswith(f"{setting}_{view.key}"):
                        st.session_state.pop(widget, None)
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
    default_count = min(display.settings.pca_components, len(default)) if display else 2
    origin_index = 0
    if previous_stamp == stamp and previous is not None:
        default = previous.model.variables
        default_count = len(previous.model.loadings[0])
        origin_label = f"Référence sauvegardée · {previous.name}"
        origins[origin_label] = pd.Index(previous.reference_rows)
        origin_index = list(origins).index(origin_label)
    elif (
        model_key is not None and (cached := st.session_state.get(cache_key)) and cached[0] == stamp
    ):
        _, fitted, _, _, fitted_rows, fitted_scope = cached
        default = fitted.variables
        default_count = len(fitted.loadings[0])
        if fitted_scope not in origins:
            origins[fitted_scope] = fitted_rows
        origin_index = list(origins).index(fitted_scope)
    restored = previous.protocol if previous_stamp == stamp and previous else None
    choices = dict(origins)
    calibration_default = TRAINING
    validation_default = NO_VALIDATION
    analysis_default = "Observations incluses"
    if restored:
        if previous.training_scope != restored.calibration_scope or (
            not set(restored.calibration_rows).issuperset(previous.reference_rows)
        ):
            calibration_default = f"Calibration sauvegardée · {restored.calibration_scope}"
            choices[calibration_default] = pd.Index(restored.calibration_rows)
        if restored.validation_rows:
            validation_default = f"Validation sauvegardée · {restored.validation_scope}"
            choices[validation_default] = pd.Index(restored.validation_rows)
        analysis_default = f"Analyse sauvegardée · {restored.analysis_scope}"
        choices[analysis_default] = pd.Index(restored.analysis_rows)
    form_key = f"advanced_fit_{view.key}_{revision}"
    rank_hint = f"diag_suggested_rank_{view.key}"
    suggestion = st.session_state.pop(rank_hint, None)
    if suggestion and suggestion[0] == stamp:
        st.session_state[f"{form_key}_components"] = suggestion[1]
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
        with st.expander("Ensembles de calibration, de validation et d’analyse"):
            st.caption(
                "Le modèle apprend sur l’ensemble d’apprentissage. La calibration "
                "fixe les seuils. Une validation tenue à l’écart mesure leur comportement. "
                "Les choix sont figés au clic sur Ajuster le modèle ACP."
            )
            calibration_options = [TRAINING, *choices]
            calibration_name = st.selectbox(
                "Calibration des seuils",
                calibration_options,
                index=calibration_options.index(calibration_default),
                key=f"{form_key}_cal",
            )
            validation_options = [NO_VALIDATION, *choices]
            validation_name = st.selectbox(
                "Validation indépendante",
                validation_options,
                index=validation_options.index(validation_default),
                key=f"{form_key}_val",
            )
            analysis_name = st.selectbox(
                "Ensemble à analyser",
                list(choices),
                index=list(choices).index(analysis_default),
                key=f"{form_key}_analysis",
            )
        train = st.form_submit_button("Ajuster le modèle ACP")
    saved = st.session_state.get(cache_key)
    if train or saved is None or saved[0] != stamp or protocol_key not in st.session_state:
        training = series.loc[origins[scope], variables]
        try:
            model = fit_exercise_pca(training, variables, int(components), cap_to_rank=not train)
            if not train and len(model.loadings[0]) < int(components):
                st.session_state[rank_hint] = (stamp, len(model.loadings[0]))
            projection = model.project(series.loc[included])
            validation = component_validation(training, model)
            protocol = assessment_protocol(
                projection.indicators,
                training.index,
                training.index if calibration_name == TRAINING else choices[calibration_name],
                included[:0] if validation_name == NO_VALIDATION else choices[validation_name],
                choices[analysis_name],
                calibration_scope=scope if calibration_name == TRAINING else calibration_name,
                validation_scope=validation_name,
                analysis_scope=analysis_name,
                same_calibration=calibration_name == TRAINING,
            )
        except (PlantEnergyModelerError, ValueError) as exc:
            st.error(str(exc))
            return
        ref = projection.scores.index[projection.scores.index.isin(training.index)]
        saved = (stamp, model, projection, validation, ref, scope)
        st.session_state[cache_key] = saved
        st.session_state[protocol_key] = protocol
        if train and display:
            display.save(pca_components=int(components), pca_variables=variables)
        if rank_hint in st.session_state:
            st.rerun()
    protocol = st.session_state[protocol_key]
    view = replace(view, visible=view.visible.intersection(protocol.analysis_rows, sort=False))
    _, model, projection, validation, ref, scope = saved
    st.caption(
        f"Référence ajustée sur {model.training_rows:,} observations complètes · {scope}. "
        f"{len(model.variables)} variables · {len(model.loadings[0])} composantes. "
        f"{len(projection.scores):,} observations projetées sur {len(included):,}."
    )
    if not protocol.validation_rows:
        st.caption(
            "Mode exploratoire sans validation indépendante. Les dépassements observés "
            "sur l’apprentissage ne mesurent pas le comportement sur de nouvelles données."
        )
    _save_snapshot(
        root, data_key, view, model, validation, ref, scope, display, protocol, saved_names
    )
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
            st.session_state["monitor_pending_context"] = data_key
            st.session_state["monitor_pending_pca"] = payload
            st.session_state["monitor_pending_limits"] = (
                payload,
                protocol,
                len(projection.indicators.index.intersection(protocol.calibration_rows)),
            )
            st.success("Modèle transféré. Choisissez SPE ou T² dans l’espace Surveillance.")
        limits = st.session_state.get("monitor_pending_limits")
        if (
            limits
            and limits[:2] == (payload, protocol)
            and (st.session_state.get("monitor_pending_context") == data_key)
        ):
            st.button(
                "Ouvrir Surveillance",
                key=f"diag_open_monitor_{view.key}",
                on_click=lambda: st.session_state.update(workspace_radio="Surveillance"),
            )
    try:
        axis, label = _time_axis(series, f"diag_dates_{view.key}")
    except PlantEnergyModelerError as exc:
        st.error(str(exc))
        return
    return SheetPCA(
        view.model_key,
        root,
        data_key,
        source_label,
        model,
        projection,
        ref,
        validation,
        protocol,
        scope,
        origins,
        series,
        axis,
        label,
    )


def _diagnostics(
    root: Path,
    frame: pd.DataFrame,
    included: pd.Index,
    view: ObservationView,
    *,
    data_key: PcaDataKey,
    display: AnalysisDisplayStore | None,
    source_label: str = "",
) -> tuple[DeltaGenerator, bool] | None:
    context = prepare_sheet_pca(
        root, frame, included, view, data_key=data_key, display=display, source_label=source_label
    )
    if context is None:
        return None
    view = replace(
        view, visible=view.visible.intersection(context.protocol.analysis_rows, sort=False)
    )
    from pca_navigation_view import render_diagnostic_navigation

    render_diagnostic_navigation(view)
    page = st.radio(
        "Graphiques de diagnostic",
        list(get_args(DiagnosticPage.__value__)),
        horizontal=True,
        key=f"diag_page_{view.key}",
    )
    if page == "Projections et validation":
        editor = _projections(
            context.model,
            context.projection,
            context.reference,
            context.validation,
            view,
            context.frame,
            context.time,
            display,
            pd.Index(context.protocol.validation_rows),
        )
        return editor, context.projection.scores.shape[1] >= 2
    editor = st.container()
    render_diagnostic_page(page, context, view)
    return editor, False


def render_diagnostic_page(
    page: str,
    context: SheetPCA,
    view: ObservationView,
    *,
    show_heading: bool = True,
    section: str | None = None,
) -> None:
    model, projection, ref = context.model, context.projection, context.reference
    series, axis, label = context.frame, context.time, context.time_label
    protocol = context.protocol
    if page == "Indicateurs T² et SPE":
        from pca_threshold_view import render_indicators

        render_indicators(protocol, projection, axis, label, view, series)
    elif page == "Contributions et mesures":
        _contributions(model, projection, series, ref, axis, label, view)
    elif page == "Inspecteur d’observations":
        from pca_investigation_view import render_inspector

        render_inspector(
            model,
            projection,
            series,
            axis,
            label,
            view,
            protocol.limits,
            pd.Index(protocol.calibration_rows),
            show_heading=show_heading,
        )
    elif page == "Reconstruction des mesures":
        from pca_investigation_view import render_reconstruction

        render_reconstruction(
            model,
            projection,
            series,
            axis,
            label,
            view,
            pd.Index(protocol.validation_rows),
            show_heading=show_heading,
        )
    elif page == "Groupes et régimes":
        from pca_regimes_view import render_regimes

        render_regimes(
            model,
            projection,
            series,
            ref,
            axis,
            view,
            limits=protocol.limits,
            origins=context.origins,
            mode=section,
            validation_rows=pd.Index(protocol.validation_rows),
        )
    elif page == "Épisodes et dérives":
        from pca_episode_view import render_episode_diagnostics

        render_episode_diagnostics(
            model, projection, series, ref, axis, label, view, protocol.limits, panel=section
        )
    elif page == "Rapport d’investigation":
        render_investigation_record(
            context.workspace,
            context.data_key,
            context.source_label,
            model,
            projection,
            series,
            axis,
            ref,
            context.scope,
            protocol,
            view,
        )
