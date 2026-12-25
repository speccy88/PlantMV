# ruff: noqa: RUF001
"""Investigation of PCA exceedance episodes, contributions, drift and physical time lags."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from observation_view import ObservationView, set_observation_selection
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_pca import DiagnosticProjection, ExploratoryPCA
from plant_energy_modeler.exploration_transforms import lag_correlations
from plant_energy_modeler.pca_contributions import contribution_values
from plant_energy_modeler.pca_drift import drift_statistics, rolling_correlation
from plant_energy_modeler.pca_episodes import (
    EpisodeOptions,
    episode_table,
    observation_segments,
    sampling_minutes,
)
from plantmv_ui import st
from plot_view import diagnostic_table, display_plotly, remember_plot_view, scoped_chart_key


def _chart(
    values: pd.DataFrame,
    axis: pd.Series,
    xlabel: str,
    ylabel: str,
    key: str,
    *,
    lower: float | None = None,
    upper: float | None = None,
    segments: pd.Series | None = None,
) -> None:
    figure = go.Figure()
    repeat = np.ones(len(values), dtype=int)
    if segments is not None and len(values) > 1:
        regions = segments.reindex(values.index).to_numpy()
        repeat[1:] += regions[1:] != regions[:-1]
    positions = np.repeat(np.arange(len(values)), repeat)
    breaks = pd.Index(positions).duplicated(keep="last")
    trace = go.Scattergl if len(values) > 1000 else go.Scatter
    for name, signal in values.items():
        y = signal.to_numpy(dtype=float)[positions]
        y[breaks] = np.nan
        figure.add_trace(
            trace(x=axis.iloc[positions], y=y, mode="lines+markers", marker_size=3, name=name)
        )
    for value in (lower, upper):
        if value is not None:
            figure.add_hline(y=value, line_dash="dash")
    figure.update_layout(xaxis_title=xlabel, yaxis_title=ylabel, height=340)
    display_plotly(figure, key=key)


def _heatmap(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    axis: pd.Series,
    xlabel: str,
    view: ObservationView,
    key: str,
) -> None:
    st.caption(
        "Chaque cellule représente une observation et une variable. Tracez un rectangle sur la "
        "carte pour transmettre les observations à la sélection commune et examiner les variables."
    )
    metric = st.selectbox(
        "Valeurs de la carte",
        [
            "SPE",
            "T² quadratique",
            "Résidu standardisé signé",
            "Écart centré-réduit",
            *projection.scores,
        ],
        key=f"{key}_metric",
    )
    data = contribution_values(model, projection, metric)
    variables = st.multiselect(
        "Variables de la carte",
        list(data),
        default=list(data)[:12],
        key=f"{key}_variables",
    )
    rows = axis.index[axis.index.isin(view.visible) & axis.index.isin(data.index) & axis.notna()]
    if not variables or rows.empty:
        st.info("Sélectionnez des variables et des observations visibles pour tracer la carte.")
        return
    # Overlay selectable cell centres because Plotly heatmaps do not emit box selections.
    page_size = max(1, min(300, 6000 // len(variables)))
    pages = (len(rows) + page_size - 1) // page_size
    page = int(st.number_input("Page d’observations", 1, pages, 1, key=f"{key}_page"))
    rows = rows[(page - 1) * page_size : page * page_size]
    st.caption(f"Page {page} sur {pages} · {len(rows)} observations affichées.")
    coords = axis.loc[rows]
    repeated = coords.duplicated().any() or not coords.is_monotonic_increasing
    x = np.arange(len(rows)) if repeated else coords.tolist()
    fig = go.Figure(
        go.Heatmap(
            z=data.loc[rows, variables].to_numpy().T,
            x=x,
            y=variables,
            colorscale="RdBu_r" if metric not in {"SPE", "T² quadratique"} else "Viridis",
            zmid=0 if metric not in {"SPE", "T² quadratique"} else None,
            colorbar_title=metric,
            hoverinfo="skip",
        )
    )
    point_rows = np.tile(rows, len(variables)).tolist()
    point_vars = np.repeat(variables, len(rows)).tolist()
    fig.add_scattergl(
        x=list(x) * len(variables),
        y=point_vars,
        mode="markers",
        marker={"opacity": 0, "size": 8},
        selected={"marker": {"opacity": 0}},
        unselected={"marker": {"opacity": 0}},
        customdata=[
            [r, v, float(value), str(moment)]
            for r, v, value, moment in zip(
                point_rows,
                point_vars,
                data.loc[rows, variables].to_numpy().T.ravel(),
                coords.tolist() * len(variables),
                strict=True,
            )
        ],
        hovertemplate=(
            "%{customdata[1]} · %{customdata[2]:.6g}<br>"
            + xlabel
            + " %{customdata[3]}<extra></extra>"
        ),
    )
    if repeated:
        st.caption("Un espacement uniforme distingue les repères répétés ou désordonnés.")
        ticks = np.linspace(0, len(rows) - 1, min(6, len(rows))).astype(int)
        fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=coords.iloc[ticks].astype(str))
    fig.update_layout(
        xaxis_title=xlabel,
        yaxis_title="Variable",
        dragmode="select",
        clickmode="event+select",
        height=max(350, min(850, 24 * len(variables) + 130)),
    )
    chart_key = scoped_chart_key(f"{key}_chart")
    saved_key = f"{key}_cells"

    def receive() -> None:
        points = st.session_state.get(chart_key, {}).get("selection", {}).get("points", [])
        cells = [
            p["customdata"]
            for p in points
            if isinstance(p.get("customdata"), list) and len(p["customdata"]) >= 2
        ]
        if cells:
            selected = tuple(sorted({int(c[0]) for c in cells}))
            st.session_state[saved_key] = tuple(dict.fromkeys(str(c[1]) for c in cells))
            set_observation_selection(view.selection_key, selected)

    with remember_plot_view(fig, chart_key):
        st.plotly_chart(
            fig,
            key=chart_key,
            on_select=receive,
            selection_mode=("points", "box"),
            config={"displayModeBar": True, "displaylogo": False},
            width="stretch",
        )
    chosen = [v for v in st.session_state.get(saved_key, ()) if v in data]
    inspected = rows[rows.isin(view.selection)]
    if chosen and len(inspected):
        st.caption("Valeurs de la sélection sur cette page")
        diagnostic_table(
            data.loc[inspected, chosen].rename_axis("Identifiant source"), width="stretch"
        )


def _drift(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    ref: pd.Index,
    axis: pd.Series,
    xlabel: str,
    segments: pd.Series,
    key: str,
    view_key: str,
) -> None:
    source = st.selectbox(
        "Type de signal",
        ["Indicateur", "Score", "Résidu standardisé signé", "Corrélation mobile"],
        key=f"{key}_source",
    )
    size = int(st.number_input("Fenêtre en observations", 2, 100000, 12, key=f"{key}_size"))
    if source == "Corrélation mobile":
        left, right = st.columns(2)
        first = left.selectbox("Première variable", model.variables, key=f"{key}_x")
        second = right.selectbox(
            "Seconde variable",
            [v for v in model.variables if v != first],
            key=f"{key}_y",
        )
        z = projection.standardized.reindex(axis.index)
        corr = rolling_correlation(z[first], z[second], segments, size)
        _chart(corr.to_frame(), axis, xlabel, "r de Pearson", f"{key}_corr", segments=segments)
        st.caption("Chaque coefficient utilise une fenêtre complète dans le même segment.")
        return
    signals = (
        projection.indicators
        if source == "Indicateur"
        else projection.scores
        if source == "Score"
        else contribution_values(model, projection, "Résidu standardisé signé")
    )
    name = st.selectbox("Signal à surveiller", list(signals), key=f"{key}_signal")
    a, b, c = st.columns(3)
    alpha = a.slider("Poids EWMA", 0.01, 1.0, 0.2, key=f"{key}_alpha")
    allowance = b.number_input("Tolérance CUSUM k (écarts-types)", 0.0, value=0.5, key=f"{key}_k")
    limit = c.number_input("Limite CUSUM h (écarts-types cumulés)", 0.01, value=5.0, key=f"{key}_h")
    signal = signals[name]
    try:
        result = drift_statistics(
            signal.reindex(axis.index),
            signal.reindex(ref),
            segments,
            window=size,
            alpha=alpha,
            allowance=allowance,
            threshold=limit,
        )
    except PlantEnergyModelerError as exc:
        st.warning(str(exc))
        return
    st.caption(
        "L’EWMA part de la moyenne d’apprentissage. Une pointe se voit dans le signal brut. "
        "Des écarts répétés de même sens peuvent accumuler un dépassement du CUSUM. "
        "Les limites choisies sont descriptives et dépendent de l’autocorrélation."
    )
    _chart(
        result[["Signal", "EWMA", "Moyenne mobile"]],
        axis,
        xlabel,
        name,
        f"{key}_raw",
        segments=segments,
    )
    _chart(
        result[["Écart-type mobile"]], axis, xlabel, "Dispersion", f"{key}_disp", segments=segments
    )
    if result["CUSUM +"].notna().any():
        _chart(
            result[["CUSUM +", "CUSUM −"]],
            axis,
            xlabel,
            "CUSUM",
            f"{key}_cusum",
            lower=-limit,
            upper=limit,
            segments=segments,
        )
    else:
        st.info("Le CUSUM est indéterminé pour un signal constant dans la référence.")
    if result["Distance de distribution"].notna().any():
        st.markdown("#### Changement de distribution entre deux fenêtres successives")
        st.caption(
            "Distance de Kolmogorov–Smirnov entre deux fenêtres complètes non chevauchantes. "
            "Une valeur proche de 1 indique des distributions empiriques très différentes."
        )
        distance = result["Distance de distribution"].dropna()
        cutoff = st.slider(
            "Seuil descriptif de changement de distribution", 0.0, 1.0, 0.5, key=f"{key}_cutoff"
        )
        detected = distance.index[distance.gt(cutoff)]
        st.caption(f"{len(detected)} comparaisons au-dessus du seuil sur {len(distance)}.")
        st.button(
            "Sélectionner les observations en fin de fenêtre signalée",
            key=f"{key}_select_shift",
            disabled=detected.empty,
            on_click=set_observation_selection,
            args=(view_key, tuple(map(int, detected))),
        )
        _chart(
            result[["Distance de distribution"]].dropna(),
            axis.loc[result["Distance de distribution"].notna()],
            xlabel,
            "Distance entre 0 et 1",
            f"{key}_ks",
            segments=segments,
            upper=cutoff,
        )


def _event_lags(
    frame: pd.DataFrame,
    axis: pd.Series,
    segments: pd.Series,
    event: pd.Series,
    suggested: list[str],
    key: str,
) -> None:
    with st.expander("Corrélations selon le délai autour de cet épisode"):
        cadence = sampling_minutes(axis)
        if cadence is None:
            st.info("Choisissez un horodatage avec au moins deux instants distincts.")
            return
        columns = [str(v) for v in frame if pd.api.types.is_numeric_dtype(frame[v])]
        columns = list(dict.fromkeys([*suggested, *columns]))
        if len(columns) < 2:
            return
        first = st.selectbox("Variable examinée à t", columns, key=f"{key}_first")
        second = st.selectbox(
            "Variable décalée", [v for v in columns if v != first], key=f"{key}_second"
        )
        margin = int(
            st.number_input(
                "Observations de contexte de chaque côté", 0, 10000, 30, key=f"{key}_margin"
            )
        )
        left, right = st.columns(2)
        step = left.number_input(
            "Pas du délai (minutes)",
            min_value=1e-8,
            value=max(1e-8, cadence),
            format="%.8g",
            key=f"{key}_step",
        )
        n = int(
            right.number_input("Nombre de pas de chaque côté de zéro", 1, 60, 5, key=f"{key}_n")
        )
        block = axis[segments.eq(segments.loc[event["Ligne initiale"]])]
        start = block.index.get_loc(event["Ligne initiale"])
        stop = block.index.get_loc(event["Ligne finale"])
        block = block.iloc[max(0, start - margin) : stop + margin + 1]
        segment = pd.DataFrame(
            {
                "t": block,
                "a": pd.to_numeric(frame.loc[block.index, first], errors="coerce"),
                "b": pd.to_numeric(frame.loc[block.index, second], errors="coerce"),
            }
        ).reset_index(drop=True)
        if segment["t"].duplicated().any():
            st.info("Des horodatages sont répétés dans la fenêtre. Le délai exact est ambigu.")
            return
        method = st.radio(
            "Séries à corréler",
            ["Mesures", "Variations sur un pas"],
            horizontal=True,
            key=f"{key}_diff",
        )
        if method == "Variations sur un pas":
            prev = segment.set_index("t")[["a", "b"]].reindex(
                segment["t"] - pd.Timedelta(step, unit="min")
            )
            segment[["a", "b"]] -= prev.to_numpy()
        delays = [i * step for i in range(-n, n + 1)]
        curve = lag_correlations(segment, segment.index, "t", "a", "b", delays)
        st.caption(
            f"Cadence médiane {cadence:.6g} min. Un délai positif compare {first} à t et {second} "
            "à t moins le délai. Seules les paires aux instants exacts sont incluses. "
            "L’autocorrélation peut produire un pic étendu. Comparez les variations sur un pas. "
            "L’antériorité temporelle ne démontre pas un lien causal."
        )
        _chart(
            curve[["r de Pearson"]],
            curve["Décalage (min)"],
            "Décalage (min)",
            "r de Pearson",
            f"{key}_curve",
        )
        diagnostic_table(curve, hide_index=True, width="stretch")


def render_episode_diagnostics(
    model: ExploratoryPCA,
    projection: DiagnosticProjection,
    series: pd.DataFrame,
    ref: pd.Index,
    axis: pd.Series,
    label: str,
    view: ObservationView,
    limits: Mapping[str, float] | pd.Series,
    *,
    panel: str | None = None,
) -> None:
    key = f"diag_episode_{view.key}"
    panel = panel or st.radio(
        "Analyse des observations ordonnées",
        ["Épisodes de dépassement", "Carte des contributions", "Dérives et corrélations mobiles"],
        key=f"{key}_panel",
        horizontal=True,
    )
    if panel == "Carte des contributions":
        _heatmap(model, projection, axis, label, view, key)
        return
    st.caption(
        "Les séries suivent l’ordre d’acquisition. Une observation absente, masquée ou "
        "inévaluable, un changement de campagne et un recul de l’horloge séparent les segments."
    )
    batch = st.selectbox(
        "Colonne de campagne ou de lot",
        [None, *series.columns],
        format_func=lambda v: v or "Aucune",
        key=f"{key}_campaign",
    )
    campaign = series[batch] if batch is not None else None
    timed = pd.api.types.is_datetime64_any_dtype(axis)
    cadence = sampling_minutes(axis)
    gap = None
    if timed:
        gap = st.number_input(
            "Intervalle maximal entre observations (minutes)",
            min_value=1e-8,
            value=max(1e-8, 3 * cadence) if cadence is not None else None,
            format="%.8g",
            key=f"{key}_gap_{st.session_state.get('diag_dates_' + view.model_key)}",
            help="La valeur initiale est trois fois la cadence médiane des intervalles positifs.",
        )
    axis = axis[axis.index.isin(view.visible)]
    valid = pd.Series(axis.index.isin(projection.indicators.index), index=axis.index)
    segments = observation_segments(axis, valid, campaign, gap)
    if panel == "Dérives et corrélations mobiles":
        _drift(model, projection, ref, axis, label, segments, key, view.selection_key)
        return
    left, right = st.columns(2)
    min_run = int(
        left.number_input("Dépassements consécutifs requis", 1, value=1, key=f"{key}_run")
    )
    tolerance = int(
        right.number_input(
            "Interruptions tolérées (observations valides)", 0, value=0, key=f"{key}_tol"
        )
    )
    minimum = (
        st.number_input("Durée minimale (minutes)", 0.0, value=0.0, key=f"{key}_dur")
        if timed
        else 0.0
    )
    left, right = st.columns(2)
    warning = left.number_input(
        "Avertissement (multiple des limites)", 0.0, value=1.0, key=f"{key}_warn"
    )
    alarm = right.number_input("Alarme (multiple des limites)", 0.0, value=1.5, key=f"{key}_alarm")
    if alarm < warning:
        st.info("Le seuil d’alarme doit être au moins égal au seuil d’avertissement.")
        return
    base = pd.Series({n: float(limits[n]) for n in ["T²", "SPE"]})
    st.caption(
        f"Avertissement si T² > {base['T²'] * warning:.5g} ou SPE > {base['SPE'] * warning:.5g}. "
        f"Alarme si T² > {base['T²'] * alarm:.5g} ou SPE > {base['SPE'] * alarm:.5g}. "
        "La durée couvre le premier et le dernier dépassement du même épisode."
    )
    options = EpisodeOptions(
        min_consecutive=min_run,
        tolerated_points=tolerance,
        min_minutes=minimum,
        max_gap_minutes=gap,
    )
    events = episode_table(
        projection.indicators, axis, base * warning, campaign=campaign, options=options
    )
    if events.empty:
        st.info("Aucun épisode ne satisfait ces critères dans les observations visibles.")
        return
    events["Niveau"] = np.where(
        events["Maximum T²"].gt(base["T²"] * alarm) | events["Maximum SPE"].gt(base["SPE"] * alarm),
        "Alarme",
        "Avertissement",
    )
    table = events.drop(columns=["Lignes", "Ligne initiale", "Ligne finale"])
    if not timed:
        table = table.drop(columns="Durée")
    diagnostic_table(table, hide_index=True, width="stretch")
    picked = st.selectbox(
        "Épisode à examiner",
        events.index.tolist(),
        format_func=lambda n: f"{n + 1} · {events.at[n, 'Début']} — {events.at[n, 'Fin']}",
        key=f"{key}_event",
    )
    event = events.loc[picked]
    rows = list(event["Lignes"])

    def select_episode() -> None:
        details = {
            "Repère": label,
            "Début": str(event["Début"]),
            "Fin": str(event["Fin"]),
            "Première observation": str(rows[0] + 1),
            "Dernière observation": str(rows[-1] + 1),
            "Indicateur": str(event["Indicateur"]),
            "Niveau": str(event["Niveau"]),
            "Maximum T²": str(event["Maximum T²"]),
            "Maximum SPE": str(event["Maximum SPE"]),
            "Dépassements": str(event["Dépassements"]),
            "Observations entre le début et la fin": str(event["Observations"]),
            "Nombre minimal de dépassements consécutifs": str(min_run),
            "Interruptions tolérées": str(tolerance),
            "Multiple d’avertissement": str(warning),
            "Multiple d’alarme": str(alarm),
        }
        if timed:
            details.update(
                {
                    "Durée": str(event["Durée"]),
                    "Durée minimale (minutes)": str(minimum),
                    "Intervalle maximal (minutes)": str(gap) if gap is not None else "Indéterminé",
                }
            )
        if campaign is not None:
            details["Colonne de campagne"] = str(batch)
            details["Campagne"] = str(campaign.loc[rows[0]])
        set_observation_selection(view.selection_key, tuple(rows))
        st.session_state[f"diag_selected_episode_{view.model_key}"] = {
            "rows": rows,
            "details": details,
            "limits": [float(base["T²"]), float(base["SPE"])],
            "model": model.model_dump_json(),
        }

    st.button(
        "Sélectionner les observations en dépassement",
        key=f"{key}_select",
        on_click=select_episode,
    )
    st.caption(
        f"Premier dépassement à l’observation {event['Ligne initiale'] + 1} · {event['Début']}."
    )
    top = pd.DataFrame(
        {
            "Contribution moyenne SPE": projection.spe_contributions.loc[rows].mean(),
            "Contribution moyenne T²": projection.t2_contributions.loc[rows].mean(),
        }
    )
    by = st.selectbox("Classer les contributions de l’épisode", list(top), key=f"{key}_rank")
    top = top.sort_values(by, ascending=False, kind="stable")
    diagnostic_table(top.rename_axis("Variable"), width="stretch")
    if timed:
        _event_lags(series, axis, segments, event, list(top.index[:3]), key)
