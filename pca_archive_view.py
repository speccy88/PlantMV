# ruff: noqa: RUF001
"""Record and retrieve numeric evidence for a PCA investigation in the current analysis."""

from html import escape
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from observation_view import ObservationView
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.investigation import Investigation, save_investigation
from plant_energy_modeler.pca_library import PcaDataKey
from plant_energy_modeler.pca_thresholds import PcaProtocol
from plantmv_ui import st
from plot_view import DiagnosticReportView


def _figures(projection: DiagnosticProjection, rows: pd.Index, limits: pd.Series) -> str:
    """Build an interactive, offline HTML figure strictly from the archived rows."""
    valid = rows[rows.isin(projection.indicators.index)]
    if valid.empty:
        return "<p>Aucune observation complète à représenter.</p>"
    values = projection.indicators.loc[valid]
    profile = projection.spe_contributions.loc[valid].mean().nlargest(12).sort_values()
    figure = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.2,
        subplot_titles=("Observations examinées", "Contributions moyennes au SPE"),
    )
    figure.add_trace(
        go.Scattergl(
            x=values["T²"],
            y=values["SPE"],
            mode="markers",
            text=valid + 1,
            hovertemplate="Observation %{text}<br>T² %{x:.6g}<br>SPE %{y:.6g}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_vline(x=float(limits["T²"]), line_dash="dash", row=1, col=1)
    figure.add_hline(y=float(limits["SPE"]), line_dash="dash", row=1, col=1)
    figure.update_xaxes(title_text="T²", row=1, col=1)
    figure.update_yaxes(title_text="SPE", row=1, col=1)
    figure.add_trace(go.Bar(x=profile.values, y=profile.index, orientation="h"), row=1, col=2)
    figure.update_layout(height=420, template="plotly_white", showlegend=False)
    return figure.to_html(full_html=False, include_plotlyjs=True)


def render_attach_figures(
    key: str,
    data_key: PcaDataKey,
    page: str,
    report: DiagnosticReportView,
    *,
    panel_key: str | None = None,
) -> None:
    if st.button(
        "Joindre les graphiques et tableaux à une investigation",
        help="Le rapport conservera aussi les points visibles hors de la sélection.",
        key=f"diag_attach_{panel_key or key}",
    ):
        model = st.session_state[f"advanced_model_{key}"][1]
        protocol = st.session_state[f"diag_protocol_{key}"]
        st.session_state[f"report_charts_{key}"] = (
            (data_key, model, protocol),
            page,
            [f.to_json() for f in report.figures],
            [table.to_csv(index=show_index) for table, show_index in report.tables],
        )
        if panel_key is None:
            st.session_state[f"open_report_{key}"] = True
            st.rerun()
        else:
            st.success("Cette vue est prête à être jointe dans le panneau Rapport d’investigation.")


def render_investigation_library(root: Path, key: str) -> None:
    panel = st.expander(
        "Investigations enregistrées", key=f"pca_archives_open_{key}", on_change="rerun"
    )
    if not panel.open:
        return
    with panel:
        records = {}
        for path in (root / "exploration" / "investigations").glob("*.zip"):
            try:
                with ZipFile(path) as archive:
                    records[path] = Investigation.model_validate_json(
                        archive.read("investigation.json")
                    )
            except (OSError, ValueError, BadZipFile, KeyError):
                st.warning(f"Archive illisible ({path.name}).")
        if not records:
            st.caption("Cette analyse ne contient aucune investigation enregistrée.")
            return
        path = st.selectbox(
            "Investigation à consulter",
            sorted(records, key=lambda p: records[p].saved_at, reverse=True),
            format_func=lambda p: f"{records[p].title} · {records[p].saved_at:%Y-%m-%d %H:%M} UTC",
            key=f"pca_archives_{key}",
        )
        record = records[path]
        st.caption(f"{record.source} · {len(record.examined_rows)} observations enregistrées")
        try:
            with ZipFile(path) as archive:
                st.dataframe(
                    pd.read_csv(archive.open("observations.csv"), nrows=100), hide_index=True
                )
                left, right = st.columns(2)
                left.download_button(
                    "Télécharger le rapport HTML",
                    archive.read("rapport.html"),
                    "investigation.html",
                    "text/html",
                    key=f"pca_report_html_{key}",
                )
                right.download_button(
                    "Télécharger les résultats et le modèle (ZIP)",
                    path.read_bytes(),
                    "investigation.zip",
                    "application/zip",
                    key=f"pca_report_zip_{key}",
                )
        except (OSError, KeyError, BadZipFile, ValueError) as exc:
            st.error(f"Lecture des résultats impossible ({exc}).")


def render_investigation_record(
    root: Path,
    data_key: PcaDataKey,
    source: str,
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    frame: pd.DataFrame,
    axis: pd.Series,
    ref: pd.Index,
    scope: str,
    protocol: PcaProtocol,
    view: ObservationView,
) -> None:
    st.markdown("#### Enregistrer une investigation")
    st.caption(
        "L’archive conserve les coefficients du modèle, les ensembles de référence, "
        "les seuils, les résultats par observation et les graphiques T²–SPE et SPE par variable. "
        "Le rapport se consulte hors ligne."
    )
    options = {"Observations visibles": view.visible}
    selected = view.visible[view.visible.isin(view.selection)]
    if len(selected):
        options = {"Sélection visible": selected, **options}
    pop = st.selectbox("Observations à consigner", list(options), key=f"record_rows_{view.key}")
    rows = options[pop]
    st.caption(
        f"{len(rows)} observations à consigner · "
        f"{rows.isin(projection.scores.index).sum()} évaluables"
    )
    staged = st.session_state.get(f"report_charts_{view.model_key}")
    attach = False
    if staged and staged[0] == (data_key, model, protocol):
        attach = st.checkbox(
            f"Inclure les graphiques ({len(staged[2])}) et tableaux ({len(staged[3])}) "
            f"de « {staged[1]} »",
            value=True,
            key=f"include_plots_{view.key}",
        )
    event = st.session_state.get(f"diag_selected_episode_{view.model_key}", {})
    same_event = (
        set(rows) == set(event.get("rows", []))
        and event.get("limits") == protocol.limits.tolist()
        and event.get("model") == model.model_dump_json()
    )
    suggested = (
        f"Investigation ACP · observations {rows.min() + 1} à {rows.max() + 1}"
        if len(rows) > 1
        else f"Investigation ACP · observation {rows[0] + 1}"
        if len(rows)
        else "Investigation ACP"
    )
    with st.form(f"pca_record_form_{view.key}"):
        title = st.text_input("Titre de l’investigation", value=suggested, max_chars=150)
        notes = st.text_area("Commentaires et hypothèses")
        conclusion = st.text_area("Conclusion confirmée par l’utilisateur (facultatif)")
        save = st.form_submit_button("Enregistrer l’investigation", disabled=rows.empty)
    if save:
        try:
            record = Investigation(
                title=title.strip() or suggested,
                source_key=data_key[0],
                source=source,
                preparation_steps=data_key[1],
                model=model,
                training_scope=scope,
                training_rows=ref.tolist(),
                protocol=protocol,
                examined_rows=rows.tolist(),
                observation_axis=str(axis.name or "Observation"),
                units={
                    k: str(v)
                    for k, v in frame.attrs.get("plantmv_units", {}).items()
                    if k in model.variables
                },
                descriptions={
                    k: str(v)
                    for k, v in frame.attrs.get("plantmv_descriptions", {}).items()
                    if k in model.variables
                },
                chart_page=staged[1] if attach else None,
                episode=event["details"] if same_event else {},
                notes=notes,
                conclusion=conclusion,
            )
            charts = _figures(projection, rows, protocol.limits)
            if attach:
                charts += f"<h2>Graphiques de la vue {escape(staged[1])}</h2>"
                include_library = not rows.isin(projection.scores.index).any()
                for spec in staged[2]:
                    charts += pio.from_json(spec).to_html(
                        full_html=False, include_plotlyjs=include_library
                    )
                    include_library = False
            save_investigation(
                root,
                record,
                projection,
                frame,
                axis,
                view.memberships,
                charts,
                tables=staged[3] if attach else None,
            )
        except (OSError, ValueError, PlantEnergyModelerError) as exc:
            st.error(f"Enregistrement impossible ({exc}).")
        else:
            st.success(
                f"Investigation « {record.title} » enregistrée. "
                "Ouvrez Investigations enregistrées pour consulter le rapport."
            )
