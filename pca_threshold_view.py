# ruff: noqa: RUF001
"""Reference populations, comparison limits and linked indicator views."""

from __future__ import annotations

from datetime import timedelta
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis_display import AnalysisDisplayStore
from observation_view import (
    ObservationView,
    add_observation_points,
    draw_selectable,
    set_observation_selection,
)
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import DiagnosticProjection
from plant_energy_modeler.pca_threshold_validation import (
    event_detection_summary,
    threshold_sensitivity,
)
from plant_energy_modeler.pca_thresholds import (
    INDICATORS,
    PERCENTILES,
    REGIONS,
    PcaProtocol,
    empirical_limits,
    indicator_regions,
    indicator_summary,
    percentile_at,
)
from plant_energy_modeler.timebase import display_timestamps
from plantmv_ui import st
from plot_view import diagnostic_table, display_plotly

TRAINING = "Utiliser l’apprentissage pour la calibration"
NO_VALIDATION = "Aucune validation indépendante"


def extend_sample_origins(
    series: pd.DataFrame, included: pd.Index, origins: dict[str, pd.Index], key: str, stamp: object
) -> None:
    """Define reusable named scopes without coupling them to the current chart filters."""
    cache_key = f"diag_samples_{key}"
    cache = st.session_state.get(cache_key)
    if cache is None or cache[0] != stamp:
        cache = (stamp, {})
        st.session_state[cache_key] = cache
    samples = cache[1]
    with st.expander("Définir un ensemble par période ou catégorie"):
        if st.checkbox("Définir un ensemble d’observations", key=f"diag_setup_sample_{key}"):
            mode = st.radio(
                "Définition de l’ensemble",
                ["Période", "Catégorie"],
                horizontal=True,
                key=f"diag_mode_sample_{key}",
            )
            rows = included[:0]
            label = ""
            if mode == "Période":
                clocks = [str(n) for n in series if not pd.api.types.is_numeric_dtype(series[n])]
                clock = st.selectbox("Colonne d’horodatage", clocks, key=f"diag_sample_time_{key}")
                if clock:
                    try:
                        timestamps, utc = display_timestamps(series[clock].loc[included])
                    except PlantEnergyModelerError as exc:
                        st.warning(str(exc))
                    else:
                        if timestamps.notna().any():
                            first = timestamps.min().floor("min").to_pydatetime()
                            last = timestamps.max().floor("min").to_pydatetime()
                            left, right = st.columns(2)
                            start = left.datetime_input(
                                "Minute de début incluse",
                                first,
                                min_value=first,
                                max_value=last,
                                format="DD/MM/YYYY",
                                step=60,
                                key=f"diag_sample_start_{key}_{clock}",
                            )
                            end = right.datetime_input(
                                "Minute de fin incluse",
                                last,
                                min_value=first,
                                max_value=last,
                                format="DD/MM/YYYY",
                                step=60,
                                key=f"diag_sample_end_{key}_{clock}",
                            )
                            if start and end:
                                stop = end + timedelta(minutes=1)
                                rows = included[(timestamps >= start) & (timestamps < stop)]
                                tz = " UTC" if utc else ""
                                date_pair = f"{start:%Y-%m-%d %H:%M} — {end:%Y-%m-%d %H:%M}"
                                label = f"{clock} · {date_pair}{tz}"
                        else:
                            st.caption("Aucun horodatage lisible dans cette colonne.")
            else:
                field = st.selectbox(
                    "Colonne catégorielle", series.columns, key=f"diag_sample_category_{key}"
                )
                values = series.loc[included, field]
                chosen = st.multiselect(
                    "Valeurs incluses",
                    values.dropna().unique().tolist(),
                    key=f"diag_sample_values_{key}_{field}",
                )
                rows = included[values.isin(chosen)]
                label = f"{field} · " + ", ".join(map(str, chosen))
            st.caption(f"{len(rows):,} observations dans cet ensemble.")
            if st.button(
                "Ajouter aux choix d’ensembles",
                key=f"diag_add_sample_{key}",
                disabled=not len(rows),
            ):
                samples[label] = rows
        origins.update(samples)


def _change_limits(
    protocol: PcaProtocol, calibration: pd.DataFrame, key: str, model_key: str
) -> None:
    custom, manual = "Percentile personnalisé", "Seuil numérique manuel"
    options = [*PERCENTILES, custom, manual]
    current = (
        manual
        if protocol.method == "manual"
        else (protocol.percentile if protocol.percentile in PERCENTILES else custom)
    )
    captions = {90: " · sensibilité élevée", 95: " · dépistage statistique", 99: " · plus sélectif"}
    choice = st.selectbox(
        "Seuil de comparaison avec les observations de référence",
        options,
        index=options.index(current),
        format_func=lambda p: (
            p if isinstance(p, str) else f"{p:g}".replace(".", ",") + " %" + captions.get(p, "")
        ),
        key=f"diag_method_{key}",
    )
    percentile = protocol.percentile
    if choice == manual:
        inputs = st.columns(2)
        limits = pd.Series(
            {
                name: panel.number_input(
                    f"Seuil manuel de {name}",
                    min_value=0.0,
                    value=float(protocol.limits[name]),
                    format="%.9g",
                    key=f"diag_manual_{key}_{name}",
                )
                for panel, name in zip(inputs, INDICATORS, strict=True)
            }
        )
    else:
        percentile = (
            st.number_input(
                "Percentile de calibration (%)",
                0.001,
                99.999,
                protocol.percentile,
                format="%.3f",
                key=f"diag_custom_level_{key}",
            )
            if choice == custom
            else float(choice)
        )
    if st.button("Appliquer les seuils", key=f"diag_apply_limits_{key}"):
        if choice != manual:
            limits = empirical_limits(calibration, percentile)
        st.session_state[f"diag_protocol_{model_key}"] = protocol.model_copy(
            update={
                "method": "manual" if choice == manual else "quantile",
                "percentile": percentile,
                "t2_limit": limits["T²"],
                "spe_limit": limits["SPE"],
            }
        )
        st.rerun()


def _reference_distribution(
    data: pd.DataFrame, calibration: pd.DataFrame, limits: pd.Series, view: ObservationView
) -> None:
    rows = data.index.intersection(view.visible)
    if not len(rows):
        return
    with st.expander("Distribution de référence et rang d’une observation"):
        if not st.checkbox("Afficher les distributions de référence", key=f"diag_ecdf_{view.key}"):
            return
        selected = rows[rows.isin(view.selection)]
        pool = selected if len(selected) else rows
        row = st.selectbox(
            "Observation examinée",
            pool.tolist(),
            format_func=lambda r: str(r + 1),
            key=f"diag_rank_row_{view.key}_{view.revision}",
        )
        for panel, name in zip(st.columns(2), INDICATORS, strict=True):
            values = calibration[name].dropna().sort_values().to_numpy()
            measured = data.loc[row, name]
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08)
            fig.add_trace(
                go.Histogram(x=values, name="Référence", marker_color="#487f9f"), row=1, col=1
            )
            fig.add_scatter(
                x=values,
                y=100 * np.arange(1, len(values) + 1) / len(values),
                mode="lines",
                line_shape="hv",
                name="Répartition cumulée",
                row=2,
                col=1,
            )
            for value, color, dash in [
                (limits[name], "#a85018", "dash"),
                (measured, "#663f97", "dot"),
            ]:
                fig.add_vline(x=value, line_color=color, line_dash=dash)
            fig.update_yaxes(title_text="Effectif", row=1, col=1)
            fig.update_yaxes(title_text="Cumul (%)", range=[0, 100], row=2, col=1)
            fig.update_xaxes(title_text=name, row=2, col=1)
            fig.update_layout(height=350, showlegend=False, margin={"t": 20, "b": 30})
            with panel:
                st.markdown(f"##### Distribution de {name}")
                display_plotly(fig, key=f"diag_distribution_{name}_{view.key}")
                rank = percentile_at(calibration[name], measured)
                st.caption(
                    f"{rank:.2f} % des valeurs de calibration sont inférieures ou égales "
                    f"à la valeur de l’observation {row + 1} ({measured:.5g}, pointillé violet). "
                    f"Le tireté orange indique le seuil ({limits[name]:.5g})."
                )


def _combined(
    data: pd.DataFrame,
    protocol: PcaProtocol,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
    normalized: bool,
) -> None:
    rows = data.index.intersection(view.visible, sort=False)
    values = data.loc[rows, list(INDICATORS)]
    limits = protocol.limits
    regions = indicator_regions(values, limits)
    st.markdown("#### Régions du diagramme T²–SPE")
    st.caption(
        "Chaque observation est classée par rapport aux deux seuils. Une valeur égale "
        "au seuil reste dans la région sans dépassement pour cet indicateur."
    )
    counts = regions.value_counts().reindex(REGIONS, fill_value=0)
    legend = pd.DataFrame(
        {
            "Région": [f"{code} · {label}" for code, label in zip("ABCD", REGIONS, strict=True)],
            "T² au-dessus": ["Non", "Oui", "Non", "Oui"],
            "SPE au-dessus": ["Non", "Non", "Oui", "Oui"],
            "Observations visibles": counts.to_numpy(),
            "Part visible (%)": 100 * counts.to_numpy() / len(values) if len(values) else np.nan,
        }
    )
    diagnostic_table(legend, hide_index=True, width="stretch")
    region = st.selectbox("Région à sélectionner", REGIONS, key=f"diag_region_{view.key}")
    selected = tuple(values.index[regions.eq(region)])
    st.button(
        "Sélectionner les observations de cette région",
        disabled=not selected,
        on_click=set_observation_selection,
        args=(view.selection_key, selected),
        key=f"diag_select_region_{view.key}",
        help="Utilisez ensuite Sélection et groupes.",
    )
    points = pd.DataFrame(index=rows)
    raw_x, raw_y = values["T²"], values["SPE"]
    coords = values.div(limits) if normalized else values
    log = st.toggle("Échelle logarithmique du diagramme", key=f"diag_log_{view.key}")
    for axis, name in zip(("x", "y"), INDICATORS, strict=True):
        points[axis] = coords[name]
    points["info"] = (
        "Observation "
        + pd.Series(rows + 1, index=rows).astype(str)
        + "<br>T² "
        + raw_x.map(lambda v: f"{v:.6g}")
        + "<br>SPE "
        + raw_y.map(lambda v: f"{v:.6g}")
        + "<br>Région · "
        + regions
    )
    if xlabel != "Observation":
        points["info"] += "<br>" + escape(xlabel) + " " + time.reindex(rows).astype(str)
    for name in INDICATORS:
        if limits[name] > 0:
            points["info"] += f"<br>{name} / seuil " + (values[name] / limits[name]).map(
                "{:.4g}".format
            )
    axes_limits = pd.Series(1.0, index=INDICATORS) if normalized else limits
    if log:
        # log10(1+x) retains the true origin and permits manual limits of zero.
        points[["x", "y"]] = np.log1p(points[["x", "y"]]) / np.log(10)
        axes_limits = np.log1p(axes_limits) / np.log(10)
        st.caption(
            "Transformation log₁₀(1 + valeur). Zéro reste à l’origine. "
            "Les infobulles conservent les valeurs mesurées."
        )
    fig = go.Figure()
    add_observation_points(fig, points, view, name="Sans groupe")
    fig.add_vline(x=axes_limits["T²"], line_dash="dash", line_color="#aa5424")
    fig.add_hline(y=axes_limits["SPE"], line_dash="dash", line_color="#aa5424")
    # Keep a visible interval on either side of each positive threshold.
    bounds = [
        max(float(points[col].max()) if len(points) else 0.0, lim, 1e-12) * 1.1
        for col, lim in zip(("x", "y"), axes_limits, strict=True)
    ]
    for region_id, code in enumerate("ABCD"):
        coordinates = []
        for i, limit in enumerate(axes_limits):
            lower, upper = (limit, bounds[i]) if region_id & (1 << i) else (0.0, limit)
            coordinates.append(lower + 0.07 * (upper - lower))
        fig.add_annotation(
            x=coordinates[0],
            y=coordinates[1],
            text=code,
            showarrow=False,
            font={"color": "#334a62", "size": 13},
            bgcolor="rgba(255,255,255,.8)",
        )
    fig.update_xaxes(range=[-0.025 * bounds[0], bounds[0]])
    fig.update_yaxes(range=[-0.025 * bounds[1], bounds[1]])
    labels = [n + (" / seuil" if normalized else "") for n in INDICATORS]
    if log:
        labels = [f"log₁₀(1 + {label})" for label in labels]
    fig.update_layout(
        xaxis_title=labels[0], yaxis_title=labels[1], height=410, margin={"t": 20, "b": 30}
    )
    draw_selectable(fig, view, key="diag_combined")


def _indicator_chart(
    name: str,
    values: pd.Series,
    limit: float,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
    normalized: bool,
) -> None:
    from advanced_pca_view import _point_plot

    _point_plot(
        time,
        values / limit if normalized else values,
        view,
        f"diag_{name}",
        xlabel,
        f"{name} / seuil" if normalized else name,
        limit=1.0 if normalized else limit,
    )
    visible = values.loc[values.index.isin(view.visible)].dropna()
    if not visible.empty:
        row = int(visible.idxmax())
        st.button(
            f"Sélectionner le maximum de {name}",
            key=f"max_{view.key}_{name}",
            on_click=set_observation_selection,
            args=(view.selection_key, (row,)),
        )
        st.caption(
            f"Maximum visible {visible.loc[row]:.4g} · observation {row + 1} · "
            f"{xlabel} {time.loc[row]}"
        )


def render_single_indicator(
    name: str,
    protocol: PcaProtocol,
    projection: DiagnosticProjection,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
    display: AnalysisDisplayStore,
) -> None:
    limit = protocol.limits[name]
    st.caption(f"Seuil de {name} · {limit:.5g} · Calibration · {protocol.calibration_scope}")
    with st.expander("Seuils de comparaison du modèle ACP"):
        calibration = projection.indicators.reindex(protocol.calibration_rows)
        _change_limits(protocol, calibration, view.key, view.model_key)
    can_normalize = limit > 0
    normalized = st.toggle(
        "Diviser par le seuil",
        value=can_normalize and display.settings.indicator_normalized,
        disabled=not can_normalize,
        help="Une valeur de 1 correspond au seuil de comparaison.",
        key=f"diag_normalized_{view.key}_{can_normalize}",
    )
    if can_normalize:
        display.save(indicator_normalized=normalized)
    else:
        st.caption("Le seuil est nul. Les valeurs sont affichées sur leur échelle d’origine.")
    _indicator_chart(name, projection.indicators[name], limit, time, xlabel, view, normalized)


def render_indicators(
    protocol: PcaProtocol,
    projection: DiagnosticProjection,
    time: pd.Series,
    xlabel: str,
    view: ObservationView,
    frame: pd.DataFrame,
) -> None:
    key = view.key
    data = projection.indicators
    calibration = data.reindex(protocol.calibration_rows)
    analysis = data.reindex(protocol.analysis_rows)
    st.markdown("#### Interprétation des indicateurs ACP")
    st.write(
        "Le T² de Hotelling mesure la distance au centre dans les variations apprises. "
        "Le SPE mesure l’erreur de reconstruction des relations entre les variables. "
        "Un dépassement statistique ne démontre pas une défaillance. Examinez les mesures et le "
        "contexte d’exploitation pour en déterminer la signification."
    )
    with st.expander("Définition mathématique et interprétation géométrique"):
        st.latex(r"t=P^\mathsf{T}z,\quad \hat z=Pt,\quad e=z-\hat z")
        st.latex(r"T^2=\sum_a t_a^2/\lambda_a,\qquad \mathrm{SPE}=\sum_j e_j^2")
        st.write(
            "Le vecteur z contient les valeurs centrées-réduites avec les paramètres "
            "d’apprentissage. Les colonnes de P sont les directions retenues. Les scores t "
            "sont les coordonnées dans cet espace. Chaque valeur propre λ mesure la "
            "variance du score correspondant. Le SPE est le carré de la distance "
            "orthogonale à l’espace de reconstruction."
        )
    _change_limits(protocol, calibration, key, view.model_key)
    unavailable = calibration.isna().any(axis=1).sum()
    method = (
        f"Percentile empirique {protocol.percentile:g} % avec interpolation linéaire"
        if protocol.method == "quantile"
        else "Seuils numériques manuels"
    )
    st.caption(
        f"{method} · Calibration · {protocol.calibration_scope} · "
        f"Analyse · {protocol.analysis_scope} · "
        f"{projection.scores.shape[1]} composante(s) retenue(s). "
        f"Observations de calibration non évaluables · {unavailable}."
    )
    if protocol.method == "quantile":
        st.caption(
            f"Environ {protocol.percentile:g} % des valeurs de calibration sont "
            "inférieures ou égales à leur seuil. Le percentile indique un rang "
            "dans cet échantillon. Il ne mesure pas une probabilité de défaillance."
        )
        ncal = len(calibration.dropna())
        if ncal * (1 - protocol.percentile / 100) < 5:
            st.warning(
                f"Avec {ncal} observations évaluables, moins de cinq observations sont "
                "attendues au-delà de ce percentile. L’estimation de la limite est peu précise."
            )
    diagnostic_table(
        indicator_summary(analysis, calibration, protocol.limits), hide_index=True, width="stretch"
    )
    if protocol.validation_rows:
        _evaluate(protocol, calibration, data, time, frame, view)
    _reference_distribution(data, calibration, protocol.limits, view)
    possible = bool(protocol.limits.gt(0).all())
    normalized = (
        st.toggle(
            "Afficher les indicateurs divisés par leur seuil",
            disabled=not possible,
            key=f"diag_normalized_{key}",
        )
        and possible
    )
    if not possible:
        st.caption("Un seuil est nul. La division par ce seuil est indéfinie.")
    elif normalized:
        st.caption("Une valeur de 1 correspond au seuil de comparaison.")
    for panel, name, title in zip(
        st.columns(2),
        INDICATORS,
        (
            "T² de Hotelling · Écart dans les variations apprises",
            "SPE · Écart aux relations habituelles entre variables",
        ),
        strict=True,
    ):
        with panel:
            st.markdown(f"#### {title}")
            _indicator_chart(
                name, data[name], protocol.limits[name], time, xlabel, view, normalized
            )
    _combined(data, protocol, time, xlabel, view, normalized)


def _evaluate(
    protocol: PcaProtocol,
    calibration: pd.DataFrame,
    data: pd.DataFrame,
    time: pd.Series,
    frame: pd.DataFrame,
    view: ObservationView,
) -> None:
    with st.expander("Évaluer les seuils sur la validation indépendante"):
        if not st.checkbox(
            "Calculer les taux et les épisodes de validation", key=f"diag_validate_{view.key}"
        ):
            return
        validation = data.reindex(protocol.validation_rows)
        n = len(validation.dropna())
        missing = len(protocol.validation_rows) - n
        st.caption(
            f"{protocol.validation_scope} · {n} observations évaluables · "
            f"{missing} observations non évaluables."
        )
        campaign = st.selectbox(
            "Colonne de campagne ou de lot",
            [None, *frame.columns],
            format_func=lambda n: n or "Aucune",
            key=f"diag_test_campaign_{view.key}",
        )
        batches = frame[campaign] if campaign is not None else None
        diagnostic_table(
            threshold_sensitivity(protocol, calibration, validation, time, batches),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Les taux portent sur les observations complètes des deux indicateurs. "
            "Chaque épisode réunit des dépassements consécutifs d’au moins un seuil. "
            "La fréquence utilise la durée calendaire entre les extrémités de la validation."
        )
        labels = st.selectbox(
            "Étiquettes de l’événement observé",
            ["Aucune", "Groupe d’événements", "Valeur d’une colonne"],
            key=f"diag_labels_{view.key}",
        )
        if labels == "Aucune":
            return
        if labels == "Groupe d’événements":
            groups = {g.name: g.rows for g in view.groups.groups}
            name = st.selectbox(
                "Groupe contenant les événements réels",
                list(groups),
                key=f"diag_event_group_{view.key}",
            )
            if name is None:
                return
            truth = pd.Series(validation.index.isin(groups[name]), index=validation.index)
        else:
            field = st.selectbox(
                "Colonne des événements réels", frame.columns, key=f"diag_event_field_{view.key}"
            )
            available = frame.loc[validation.index, field].dropna()
            categories = st.multiselect(
                "Valeurs désignant un événement",
                available.unique().tolist(),
                key=f"diag_event_values_{view.key}_{field}",
            )
            if not categories:
                return
            truth = available.isin(categories)
        diagnostic_table(
            event_detection_summary(validation, truth, protocol.limits, time, batches),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Les observations étiquetées hors événement servent de négatifs. Le délai "
            "va du début de l’épisode réel au premier dépassement dans cet épisode."
        )
