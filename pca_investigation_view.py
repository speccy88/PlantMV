# ruff: noqa: RUF001
"""Compare PCA contribution profiles and inspect observations in their original units."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from observation_view import ObservationView, add_observation_points, draw_selectable
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.pca_contributions import (
    RANKINGS,
    SOURCE_ORDER,
    compare_contributions,
    contribution_values,
    measurement_profile,
)
from plant_energy_modeler.pca_reconstruction import reconstruct_variable, validation_errors
from plant_energy_modeler.pca_thresholds import percentile_at
from plantmv_ui import st
from plot_view import diagnostic_table, display_plotly


def _profile_rows(
    choice: str, profiles: dict, visible: pd.Index, time: pd.Series, key: str
) -> pd.Index:
    if choice == "Observation individuelle":
        row = st.selectbox(
            "Numéro d’observation", visible, format_func=lambda i: str(i + 1), key=key
        )
        return pd.Index([row])
    if choice == "Période":
        dates = time.loc[visible].dropna()
        low, high = dates.min().to_pydatetime(), dates.max().to_pydatetime()
        left, right = st.columns(2)
        start = left.datetime_input("Début inclus", value=low, key=f"start_{key}")
        end = right.datetime_input("Fin incluse", value=high, key=f"end_{key}")
        return dates.index[dates.between(start, end)]
    return profiles[choice]


def _metadata(table: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    for field, key in [("Unité", "plantmv_units"), ("Description", "plantmv_descriptions")]:
        metadata = frame.attrs.get(key, {})
        if any(metadata.get(col) for col in result.index):
            result.insert(0, field, result.index.map(metadata))
    return result


def _series_chart(
    frame: pd.DataFrame, x: pd.Series, variable: str, xlabel: str, view: ObservationView, key: str
) -> None:
    values = pd.to_numeric(frame[variable], errors="coerce")
    rows = view.visible
    points = pd.DataFrame({"x": x.reindex(rows), "y": values.reindex(rows)}).dropna()
    points["info"] = "Observation " + (points.index + 1).astype(str) + " · " + points.y.astype(str)
    fig = go.Figure()
    add_observation_points(fig, points, view, name="Sans groupe")
    fig.update_layout(xaxis_title=xlabel, yaxis_title=variable, height=310)
    draw_selectable(fig, view, key=key)


def render_contributions(
    model: ExploratoryPCA,
    proj: DiagnosticProjection,
    frame: pd.DataFrame,
    ref: pd.Index,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
) -> None:
    visible = proj.scores.index.intersection(view.visible, sort=False)
    if visible.empty:
        st.info("Aucune observation complète dans les filtres actifs.")
        return
    groups = {}
    if view.selection:
        active = visible[visible.isin(view.selection)]
        if len(active):
            groups["Sélection active"] = active
    groups.update(
        {f"Groupe · {g}": r for g, r in view.rows_by_group(visible).items() if g and len(r)}
    )
    for metric in ("SPE", "T²"):
        extreme = proj.indicators.loc[visible, metric].idxmax()
        groups[f"Maximum {metric} visible"] = pd.Index([extreme])
    groups["Toutes les observations visibles"] = visible
    choices = ["Observation individuelle"]
    if pd.api.types.is_datetime64_any_dtype(time) and time.loc[visible].notna().any():
        choices.append("Période")
    left, right = st.columns(2)
    with left:
        selected = st.selectbox(
            "Profil à examiner", [*groups, *choices], key=f"diag_target_{view.key}"
        )
        focus = _profile_rows(selected, groups, visible, time, f"diag_focus_rows_{view.key}")
    with right:
        others = {"Référence du modèle": ref}
        complement = visible[~visible.isin(focus)]
        if len(complement):
            others["Autres observations visibles"] = complement
        others.update({k: v for k, v in groups.items() if k != selected})
        compared = st.selectbox(
            "Profil de comparaison", [*others, *choices], key=f"diag_compare_{view.key}"
        )
        other = _profile_rows(compared, others, visible, time, f"diag_other_rows_{view.key}")
    if not len(focus) or not len(other):
        st.info("Un profil est vide. Ajustez les dates ou choisissez un autre ensemble.")
        return
    st.caption(
        f"Profil examiné · {len(focus)} observations. Comparaison · {len(other)} observations. "
        f"Observations communes aux deux profils · {len(focus.intersection(other))}."
    )
    questions = {
        "SPE": "Quelles variables expliquent l’erreur de reconstruction ? · SPE",
        "T² quadratique": (
            "Quelles variables expliquent le déplacement dans le modèle ? · T² quadratique"
        ),
        "T² signé": "Dans quelle direction se produit le déplacement pondéré ? · T² signé",
        "T² par composante": "Quelles composantes expliquent le déplacement ? · T² par composante",
        "Écart centré-réduit": "Quelles mesures sont plus hautes ou plus basses ? · Écart réduit",
        "Profils": "Quelles variables distinguent les deux profils ? · Moyennes et dispersion",
        **{
            c: f"Quelles variables déplacent le score sur {c} ? · Contributions à {c}"
            for c in proj.scores
        },
    }
    metric = st.selectbox(
        "Question à examiner",
        list(questions),
        format_func=questions.get,
        key=f"diag_contrib_{view.key}",
    )
    order = st.selectbox(
        "Classement des barres",
        RANKINGS,
        key=f"diag_rank_contrib_{view.key}",
        help="Valeur ascendante et Valeur descendante trient les moyennes du profil à examiner. "
        "Le profil de comparaison suit le même ordre.",
    )
    values = contribution_values(
        model, proj, "Écart centré-réduit" if metric == "Profils" else metric
    )
    if order == SOURCE_ORDER and metric != "T² par composante":
        values = values.reindex(columns=frame.columns.intersection(values.columns, sort=False))
    means = compare_contributions(values, focus, other, order)
    chart = go.Figure()
    colors = {f"Groupe · {g.name}": g.color for g in view.groups.groups}
    for col, name, indices, color in [
        ("Profil examiné", selected, focus, "#237495"),
        ("Comparaison", compared, other, "#8996a4"),
    ]:
        chart.add_bar(
            x=means.index,
            y=means[col].tolist(),
            name=f"{name} ({len(indices)})",
            marker_color=colors.get(name, color),
        )
    chart.update_layout(
        height=460 if len(means) > 15 else 370,
        barmode="group",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
        xaxis={
            "type": "category",
            "categoryorder": "array",
            "categoryarray": means.index.tolist(),
            "tickangle": -90 if len(means) > 15 else None,
            "automargin": True,
        },
        yaxis={"zeroline": True, "zerolinecolor": "#606d7b", "rangemode": "tozero"},
        yaxis_title="Écart centré-réduit" if metric == "Profils" else metric,
    )
    display_plotly(chart, key=f"diag_bars_{view.key}", width="stretch")
    if metric == "SPE":
        st.caption(
            "La moyenne des carrés des résidus standardisés est calculée par variable. "
            "La somme donne le SPE moyen du profil examiné."
        )
        details = measurement_profile(model, proj, focus)
        baseline = proj.spe_contributions.loc[ref].mean()
        details["SPE moyen de référence"] = baseline
        details["Différence de SPE avec la référence"] = details["Contribution SPE"] - baseline
        ranked = details["Part du SPE (%)"].dropna().sort_values(ascending=False)
        if not ranked.empty:
            with st.expander("Pareto de l’erreur de reconstruction"):
                pareto = go.Figure(go.Bar(x=ranked.index, y=ranked, name="Part par variable"))
                pareto.add_scatter(
                    x=ranked.index, y=ranked.cumsum(), name="Part cumulée", mode="lines+markers"
                )
                pareto.update_layout(yaxis_title="Part du SPE moyen (%)", yaxis_range=[0, 100])
                display_plotly(pareto, key=f"diag_pareto_{view.key}")
                st.caption(
                    f"{ranked.index[0]} représente {ranked.iloc[0]:.1f} % "
                    "de l’erreur de reconstruction du profil."
                )
        with st.expander("Mesures, résidus et parts du SPE"):
            diagnostic_table(_metadata(details.loc[means.index], frame), width="stretch")
    elif metric == "T² signé":
        st.caption(
            "Le signe décrit une direction dans l’espace pondéré. Des déplacements "
            "opposés peuvent s’annuler dans cette moyenne. Pour leur amplitude, "
            "consultez le T² quadratique. L’écart centré-réduit indique le sens de la mesure."
        )
        diagnostic_table(
            compare_contributions(proj.t2_contributions, focus, other, SOURCE_ORDER)
            .loc[means.index]
            .rename(
                columns={
                    "Profil examiné": "T² quadratique moyen du profil",
                    "Comparaison": "T² quadratique moyen de comparaison",
                }
            )
        )
    elif metric == "T² quadratique":
        st.caption(
            "La somme des contributions non négatives donne le T² moyen de chaque profil. "
            "Pour voir le sens du déplacement, choisissez T² signé dans Question à examiner."
        )
    elif metric.startswith("T²"):
        st.caption("La somme des contributions non négatives donne le T² moyen de chaque profil.")
    elif metric == "Profils":
        measured = proj.standardized * model.scale + model.center
        diagnostic_table(
            _metadata(
                pd.DataFrame(
                    {
                        "Moyenne examinée": measured.loc[focus].mean(),
                        "Moyenne de comparaison": measured.loc[other].mean(),
                        "Écart-type examiné": measured.loc[focus].std(),
                        "Écart-type de comparaison": measured.loc[other].std(),
                        "Différence des moyennes": measured.loc[focus].mean()
                        - measured.loc[other].mean(),
                    }
                ).loc[means.index],
                frame,
            )
        )
    elif metric in proj.scores:
        st.caption(
            f"La somme des contributions signées des variables donne le score moyen sur {metric}."
        )
    else:
        st.caption("Les mesures sont exprimées en écarts-types de la référence d’apprentissage.")
    variable = st.selectbox(
        "Mesure à examiner dans la source",
        model.variables if metric == "T² par composante" else means.index,
        key=f"diag_measure_{view.key}",
    )
    _series_chart(frame, time, variable, xlabel, view, "diag_measure")
    st.caption(
        f"La moyenne d’apprentissage de {variable} est de "
        f"{model.center[model.variables.index(variable)]:.5g}."
    )
    with st.expander("Horodatages et mesures du profil examiné"):
        observations = proj.indicators.loc[focus].copy()
        observations.insert(0, f"Mesure ({variable})", frame.loc[focus, variable])
        if xlabel != "Observation":
            observations.insert(0, xlabel, time.loc[focus])
        observations.insert(0, "Observation", observations.index + 1)
        diagnostic_table(observations, hide_index=True, width="stretch")
    with st.expander("Contributions moyennes du profil"):
        diagnostic_table(means)


def render_inspector(
    model: ExploratoryPCA,
    proj: DiagnosticProjection,
    frame: pd.DataFrame,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
    limits: pd.Series,
    calibration: pd.Index,
    *,
    show_heading: bool = True,
) -> None:
    """Read the shared source-row selection, including unprojectable observations."""
    if show_heading:
        st.markdown("#### Inspecteur d’observations")
    active = view.visible[view.visible.isin(view.selection)]
    rows = active if len(active) else view.visible
    if rows.empty:
        st.info("Aucune observation à examiner dans la vue.")
        return
    row = st.selectbox(
        "Observation à examiner",
        rows.tolist(),
        format_func=lambda i: str(i + 1),
        key=f"inspect_row_{view.key}",
    )
    st.caption(f"Groupes · {' · '.join(view.memberships.get(row, [])) or 'Sans groupe'}")
    if xlabel != "Observation":
        st.write(f"{xlabel} · {time.loc[row]}")
    tags = [col for col in frame if col not in model.variables and col != time.name]
    if tags:
        tag = st.selectbox(
            "Identifiant ou lot dans la source",
            [None, *tags],
            format_func=lambda x: x or "Aucun",
            key=f"inspect_id_{view.key}",
        )
        if tag is not None:
            st.write(f"{tag} · {frame.at[row, tag]}")
    if row not in proj.scores.index:
        table = pd.DataFrame(
            {"Valeur dans la source": frame.loc[row, model.variables].astype("string")}
        )
        numeric = pd.to_numeric(table.iloc[:, 0], errors="coerce").astype(float)
        table["Mesure exploitable"] = np.isfinite(numeric)
        st.info("Observation incomplète. Les indicateurs et les scores sont indéterminés.")
        diagnostic_table(_metadata(table, frame))
        return
    details = measurement_profile(model, proj, pd.Index([row]))
    indicator = proj.indicators.loc[row]
    baseline = proj.indicators.loc[proj.indicators.index.intersection(calibration)]
    summary = pd.DataFrame({"Valeur": indicator, "Seuil": limits.reindex(indicator.index)})
    summary["Ratio au seuil"] = summary["Valeur"] / summary["Seuil"].where(summary["Seuil"] > 0)
    summary["Référence inférieure ou égale (%)"] = pd.Series(
        {name: percentile_at(baseline[name], indicator[name]) for name in indicator.index}
    )
    diagnostic_table(summary.rename_axis("Indicateur"), width="stretch")
    conditions = []
    for name in indicator.index:
        if pd.notna(summary.at[name, "Seuil"]):
            relation = "dépasse" if indicator[name] > summary.at[name, "Seuil"] else "respecte"
            conditions.append(f"{name} {relation} son seuil")
    if conditions:
        st.write(f"Observation {row + 1} · " + ", ".join(conditions) + ".")
    dominant = details["Part du SPE (%)"].dropna().nlargest(2)
    if not dominant.empty:
        joined = " et ".join(dominant.index)
        st.write(f"{joined} représentent {dominant.sum():.1f} % de l’erreur de reconstruction.")
    leading = details["Contribution T²"].idxmax()
    far = details["Écart centré-réduit"].abs().idxmax()
    st.caption(
        f"Plus grande contribution quadratique au T² · {leading} "
        f"({details.at[leading, 'Contribution T²']:.4g}). "
        f"Plus grand écart à la moyenne d’apprentissage · {far} "
        f"({details.at[far, 'Écart centré-réduit']:+.3g} écarts-types). "
        f"Les {len(details)} mesures sont finies. Le rang est calculé sur "
        f"{len(baseline)} observations de calibration."
    )
    with st.expander("Scores de l’observation sur les composantes retenues"):
        diagnostic_table(proj.scores.loc[row].rename("Score").rename_axis("Composante"))
    st.markdown("##### Mesures et contributions par variable")
    st.caption("Sélectionnez une ligne pour examiner la mesure dans son contexte.")
    table = _metadata(details, frame).reset_index()
    event = diagnostic_table(
        table,
        on_select="rerun",
        selection_mode="single-row",
        key=f"inspect_table_{view.key}",
        hide_index=True,
        width="stretch",
    )
    pointer = event.selection.rows
    variable = (
        table.at[pointer[0], "Variable"]
        if pointer
        else st.selectbox("Mesure à afficher", details.index, key=f"inspect_variable_{view.key}")
    )
    chart_type = st.radio(
        "Graphique de la mesure",
        ["Série", "Distribution", "Nuage de points"],
        horizontal=True,
        key=f"inspect_chart_type_{view.key}",
    )
    if chart_type == "Distribution":
        values = pd.to_numeric(frame.loc[view.visible, variable], errors="coerce")
        fig = go.Figure(go.Histogram(x=values, name=variable))
        fig.add_vline(
            x=details.at[variable, "Valeur mesurée"],
            line_color="#ab4519",
            annotation_text=f"Observation {row + 1}",
        )
        fig.update_layout(xaxis_title=variable, yaxis_title="Effectif")
        display_plotly(fig, key=f"inspect_hist_{view.key}")
    elif chart_type == "Série":
        _series_chart(frame, time, variable, xlabel, view, f"inspect_series_{variable}")
    else:
        other = st.selectbox(
            "Autre mesure (axe X)",
            [v for v in model.variables if v != variable],
            key=f"inspect_scatter_x_{view.key}",
        )
        x = pd.to_numeric(frame[other], errors="coerce")
        _series_chart(frame, x, variable, other, view, f"inspect_xy_{variable}_{other}")


def render_reconstruction(
    model: ExploratoryPCA,
    proj: DiagnosticProjection,
    frame: pd.DataFrame,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
    validation_rows: pd.Index,
    *,
    show_heading: bool = True,
) -> None:
    if show_heading:
        st.markdown("#### Reconstruction des mesures")
    variable = st.selectbox("Variable à reconstruire", model.variables, key=f"recon_var_{view.key}")
    method = st.radio(
        "Méthode de reconstruction",
        ["Reconstruction ACP classique", "Estimation à partir des autres variables"],
        horizontal=True,
        key=f"recon_method_{view.key}",
    )
    masked = method == "Estimation à partir des autres variables"
    if masked:
        st.caption(
            "La mesure choisie est masquée. Les autres mesures disponibles servent "
            "à l’estimer si elles déterminent sa valeur dans le modèle. "
            "La contribution au SPE conserve la définition ACP classique."
        )
    else:
        st.caption(
            "L’ACP utilise toutes les mesures de l’observation, y compris celle examinée. "
            "Le résidu signé est la valeur mesurée moins la valeur reconstruite."
        )
    rows = view.visible
    values = reconstruct_variable(model, frame.loc[rows], variable, masked=masked)
    valid = values["Valeur reconstruite"].notna().sum()
    st.caption(f"Estimations disponibles · {valid} sur {len(rows)} observations visibles.")
    if valid == 0:
        st.info(
            "Reconstruction indéterminée pour les observations visibles avec ces mesures "
            "et ce nombre de composantes."
        )
    panels = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09)
    for name, color, panel in [
        ("Valeur mesurée", "#237495", 1),
        ("Valeur reconstruite", "#be662e", 1),
        ("Résidu signé", "#6d5592", 2),
        ("Contribution SPE classique", "#477d63", 3),
    ]:
        panels.add_trace(
            go.Scattergl(
                x=time.reindex(rows),
                y=values[name],
                name=name,
                mode="markers",
                marker={"color": color, "size": 5},
                customdata=rows.to_numpy().reshape(-1, 1),
                hovertemplate="%{x}<br>%{y:.6g}<extra>%{fullData.name}</extra>",
            ),
            row=panel,
            col=1,
        )
    unit = frame.attrs.get("plantmv_units", {}).get(variable)
    panels.update_yaxes(title_text=f"{variable} ({unit})" if unit else variable, row=1, col=1)
    panels.update_yaxes(title_text=f"Résidu ({unit})" if unit else "Résidu", row=2, col=1)
    panels.update_yaxes(title_text="Contribution SPE", row=3, col=1)
    panels.update_xaxes(title_text=xlabel, row=3, col=1)
    panels.update_layout(height=620, legend={"y": -0.1})
    draw_selectable(panels, view, key=f"reconstruction_{variable}_{masked}")
    st.markdown("##### Erreurs en validation indépendante")
    if validation_rows.empty:
        st.info("Définissez un ensemble de validation indépendant pour mesurer les erreurs.")
        return
    held_out = frame.loc[validation_rows]
    if st.checkbox("Évaluer toutes les variables du modèle", key=f"recon_all_{view.key}"):
        evaluate = model.variables
    else:
        evaluate = [variable]
    report = {}
    for col in evaluate:
        result = reconstruct_variable(model, held_out, col, masked=masked)
        report[col] = validation_errors(result)
        if col == variable:
            errors = result["Résidu signé"].dropna()
            if not errors.empty:
                fig = go.Figure(go.Histogram(x=errors))
                fig.update_layout(xaxis_title=f"Erreur signée · {variable}", yaxis_title="Effectif")
                display_plotly(fig, key=f"recon_errors_{view.key}")
    diagnostic_table(
        _metadata(pd.DataFrame(report).T.rename_axis("Variable"), frame), width="stretch"
    )
    st.caption(
        "Le R² compare les erreurs quadratiques à la dispersion autour de la moyenne "
        "des valeurs mesurées en validation. Le biais est la moyenne des erreurs signées."
    )
