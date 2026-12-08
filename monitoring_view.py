# ruff: noqa: RUF001
"""Design, save and run local process-monitoring views."""

from __future__ import annotations

import base64
import time
from collections.abc import Callable, Collection
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.exercise_monitoring import (
    ControlLimit,
    MonitoringReadings,
    MonitoringView,
    alarm_episodes,
    calibrated_limit,
    evaluate_monitoring,
    measured_signal,
    ordered_readings,
    predicted_signal,
    save_monitoring,
    saved_monitoring,
)
from plant_energy_modeler.exercise_pca import ExploratoryPCA, fit_exercise_pca
from plant_energy_modeler.exercise_predictive import PredictiveArtifact
from plot_view import display_plotly

_ERRORS = (PlantEnergyModelerError, ValueError, OSError, KeyError)


def _range(order: pd.Series, clock: str | None, key: str, *, reference: bool) -> pd.Index:
    if not len(order):
        return order.index
    first, last = order.iloc[0], order.iloc[-1]
    default_end = order.iloc[(len(order) - 1) // 2] if reference else last
    if clock is None:
        minimum, maximum = int(order.min()), int(order.max())
        if minimum == maximum:
            return order.index
        start, end = st.slider(
            "Intervalle des observations",
            minimum,
            maximum,
            (minimum, int(default_end)),
            key=f"{key}_range",
        )
    else:
        left, right = st.columns(2)
        start = left.datetime_input(
            "Début de référence" if reference else "Début de relecture",
            value=first.floor("min").to_pydatetime(),
            format="DD/MM/YYYY",
            step=60,
            key=f"{key}_start",
        )
        end = right.datetime_input(
            "Fin de référence" if reference else "Fin de relecture",
            value=default_end.floor("min").to_pydatetime(),
            format="DD/MM/YYYY",
            step=60,
            key=f"{key}_end",
        )
        if start is None or end is None:
            return order.index[:0]
        # Both controls display minutes. Include all readings in the selected final minute.
        start = start.replace(second=0, microsecond=0)
        end = end.replace(second=0, microsecond=0) + timedelta(minutes=1)
        st.caption("Les minutes de début et de fin sont incluses.")
        return order.index[order.ge(start) & order.lt(end)]
    return order.index[order.between(start, end)]


def _pending_predictions() -> list[PredictiveArtifact]:
    payloads = st.session_state.get("monitor_pending_predictions", [])
    if isinstance(payloads, dict):
        payloads = list(payloads.values())
    entries = [*payloads] if isinstance(payloads, (list, tuple)) else []
    single = st.session_state.get("monitor_pending_prediction")
    if single is not None:
        entries.append(single)
    models = [PredictiveArtifact.model_validate_json(entry) for entry in entries]
    return list({predicted_signal(model): model for model in models}.values())


def _choose_models(numeric: list[str], key: str) -> tuple[str, object, list[PredictiveArtifact]]:
    choices = ["Ajuster sur une référence", "Importer un modèle ACP", "Sans ACP"]
    supplied = st.session_state.get("monitor_pending_pca")
    if supplied is not None:
        choices.insert(0, "Modèle de l’analyse ACP")
    kind = st.selectbox("Modèle de détection", choices, key=f"{key}_pca_kind")
    definition: object = None
    if kind == "Ajuster sur une référence":
        variables = st.multiselect(
            "Variables du modèle de détection",
            numeric,
            default=[name for name in numeric if not name.startswith("_")][:5],
            key=f"{key}_x",
        )
        components = st.number_input(
            "Composantes retenues",
            1,
            max(1, len(variables)),
            min(2, max(1, len(variables) - 1)),
            key=f"{key}_k",
        )
        definition = (variables, int(components))
    elif kind == "Modèle de l’analyse ACP":
        definition = ExploratoryPCA.model_validate_json(supplied)
        st.caption("Variables ACP · " + ", ".join(definition.variables))
    elif kind == "Importer un modèle ACP":
        uploaded = st.file_uploader(
            "Modèle ACP enregistré (JSON)", type="json", key=f"{key}_pca_upload"
        )
        if uploaded is not None:
            definition = ExploratoryPCA.model_validate_json(uploaded.getvalue())

    models = {predicted_signal(model): model for model in _pending_predictions()}
    uploads = st.file_uploader(
        "Capteurs logiciels enregistrés (JSON)",
        type="json",
        accept_multiple_files=True,
        key=f"{key}_pred_upload",
        help="Chaque capteur estime sa cible à partir des mesures disponibles au même instant.",
    )
    for attachment in uploads:
        incoming = PredictiveArtifact.model_validate_json(attachment.getvalue())
        models[predicted_signal(incoming)] = incoming
    chosen = (
        st.multiselect(
            "Prévisions à surveiller",
            list(models),
            default=list(models),
            key=f"{key}_predictors",
        )
        if models
        else []
    )
    if not models:
        st.caption(
            "La page de modélisation prédictive permet de transférer ou d’exporter les modèles."
        )
    return kind, definition, [models[name] for name in chosen]


def _designer(
    source: pd.DataFrame,
    visible: pd.DataFrame,
    key: str,
    selected: Collection[int],
) -> MonitoringView | None:
    clock_options = source.columns.tolist()
    dates = source.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    suggested = (
        dates[0]
        if dates
        else next(
            (
                n
                for n in clock_options
                if n.casefold() in {"time", "date", "datetime", "horodatage"}
            ),
            None,
        )
    )
    name = st.text_input("Nom de la vue de surveillance", key=f"{key}_view_name")
    clock = st.selectbox(
        "Axe de surveillance",
        [None, *clock_options],
        index=1 + clock_options.index(suggested) if suggested is not None else 0,
        format_func=lambda n: n or "Numéro d’observation",
        key=f"{key}_clock",
    )
    numeric = [c for c in source.select_dtypes(include="number").columns if c != clock]
    kind, model_data, predictions = _choose_models(numeric, key)
    ref_options = ["Intervalle des données visibles", "Toutes les observations visibles"]
    if selected:
        ref_options.append("Sélection graphique")
    choice = st.radio("Référence de fonctionnement", ref_options, key=f"{key}_reference")
    subset, order, utc = ordered_readings(visible, clock)
    if utc:
        st.caption("Horodatages affichés en UTC.")
    if choice == "Sélection graphique":
        subset = subset.loc[subset.index.isin(selected)]
    elif choice == ref_options[0]:
        subset = subset.loc[_range(order, clock, f"{key}_ref_{clock}", reference=True)]
    st.caption(f"{len(subset):,} observations dans la référence.")
    channels = st.multiselect(
        "Mesures de procédé à afficher",
        numeric,
        default=[name for name in numeric if not name.startswith("_")][:1],
        key=f"{key}_raw",
    )
    enabled_pca = kind != "Sans ACP"
    initial = ["T²", "SPE"] if enabled_pca else []
    available = list(
        dict.fromkeys(
            [
                *initial,
                *map(measured_signal, channels),
                *(measured_signal(m.target) for m in predictions),
                *map(predicted_signal, predictions),
            ]
        )
    )
    detect = st.multiselect(
        "Signaux avec limites statistiques", available, default=initial, key=f"{key}_detect"
    )
    frozen = None
    handoff = st.session_state.get("monitor_pending_limits")
    if (
        kind == "Modèle de l’analyse ACP"
        and handoff
        and handoff[0] == st.session_state.get("monitor_pending_pca")
    ):
        _, protocol, count = handoff
        if st.checkbox(
            "Utiliser les seuils supérieurs figés des diagnostics ACP",
            value=True,
            key=f"{key}_use_frozen_limits",
        ):
            frozen = protocol
            st.caption(
                f"Calibration {protocol.calibration_scope} · {count} observations · "
                f"T² {protocol.t2_limit:.6g} · SPE {protocol.spe_limit:.6g}. "
                "La plage de référence et les réglages ci-dessous s’appliquent aux autres signaux."
            )
    elif enabled_pca:
        st.caption(
            "Pour évaluer la surveillance sur des données indépendantes, ajustez le modèle "
            "et calibrez ses seuils sur deux ensembles disjoints dans Diagnostics ACP. "
            "Transférez ensuite le modèle avec ses seuils figés."
        )
    direction = st.selectbox(
        "Côtés à surveiller", ["Limite haute", "Limite basse", "Deux limites"], key=f"{key}_sides"
    )
    diagram = st.file_uploader(
        "Schéma de procédé à afficher dans la vue",
        type=["png", "jpg", "jpeg"],
        key=f"{key}_diagram",
    )
    method = st.selectbox(
        "Méthode des limites initiales",
        ["Quantile empirique", "Écarts-types"],
        key=f"{key}_method",
    )
    if method == "Quantile empirique":
        level = st.selectbox(
            "Quantile de référence", [0.95, 0.99], format_func=lambda q: f"{q:.0%}", key=f"{key}_q"
        )
    else:
        level = st.number_input(
            "Multiplicateur de l’écart-type de référence", 0.1, 20.0, 3.0, key=f"{key}_sigma"
        )
    if not st.button("Préparer la vue de surveillance", key=f"{key}_fit"):
        return None
    if not name.strip():
        raise ValueError("Donnez un nom à la vue.")
    if subset.empty:
        raise ValueError("La référence doit contenir des observations.")
    if kind == "Ajuster sur une référence":
        variables, components = model_data
        pca = fit_exercise_pca(subset, variables, components)
    elif kind == "Sans ACP":
        pca = None
    elif isinstance(model_data, ExploratoryPCA):
        pca = model_data
    else:
        raise ValueError("Importez le modèle ACP.")
    ref_order = order.loc[subset.index]
    view = MonitoringView(
        name=name.strip(),
        reference_rows=len(subset),
        reference_range=(
            f"{choice} · {ref_order.iloc[0]} — {ref_order.iloc[-1]}"
            + (
                f" · Seuils ACP figés · {frozen.calibration_scope} ({count} observations)"
                if frozen is not None
                else ""
            )
        ),
        reference_source=key,
        clock=clock,
        pca=pca,
        predictions=predictions,
        measurements=channels,
        diagram=base64.b64encode(diagram.getvalue()) if diagram is not None else None,
    )
    refs = evaluate_monitoring(view, subset)
    limits = [
        ControlLimit(
            name=f"Limite de {signal}",
            signal=signal,
            method=frozen.method,
            upper=frozen.limits[signal],
            parameter=frozen.percentile / 100 if frozen.method == "quantile" else None,
        )
        if frozen is not None and signal in ("T²", "SPE")
        else calibrated_limit(
            signal,
            refs.values[signal],
            "quantile" if method == "Quantile empirique" else "sigma",
            level,
            sides={"Limite haute": "upper", "Limite basse": "lower", "Deux limites": "both"}[
                direction
            ],
        )
        for signal in detect
    ]
    return view.model_copy(update={"limits": limits, "panels": view.channels()})


def _edit_view(view: MonitoringView, root: Path, key: str) -> None:
    state = f"{key}_draft"
    st.markdown(f"#### Configuration de la vue · {view.name}")
    st.caption(
        f"Calibrage des limites · {view.reference_rows:,} observations · {view.reference_range}"
    )
    if view.pca is not None:
        st.caption(
            f"Modèle ACP · {view.pca.training_rows:,} observations complètes d’apprentissage."
        )
    channels = view.channels()
    panels = st.multiselect(
        "Graphiques de la vue", channels, default=view.panels, key=f"{key}_panels"
    )
    if view.limits:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Nom": rule.name,
                        "Niveau": rule.severity,
                        "Signal": rule.signal,
                        "Basse": rule.lower,
                        "Haute": rule.upper,
                        "Méthode": {
                            "manual": "Manuelle",
                            "sigma": "Écart-type",
                            "quantile": "Quantile empirique",
                        }[rule.method],
                    }
                    for rule in view.limits
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    with st.expander("Configurer un avertissement ou une alarme"):
        existing = {rule.name: rule for rule in view.limits}
        edit = st.selectbox(
            "Règle à modifier",
            [None, *existing],
            format_func=lambda n: n or "Nouvelle règle",
            key=f"{key}_edit",
        )
        rule = existing.get(edit)
        with st.form(f"{key}_alarm_form_{edit}"):
            rule_name = st.text_input("Nom de la règle", value=rule.name if rule else "")
            signal = st.selectbox(
                "Signal surveillé", channels, index=channels.index(rule.signal) if rule else 0
            )
            severity = st.selectbox(
                "Niveau",
                ["Avertissement", "Alarme"],
                index=int(rule is not None and rule.severity == "Alarme"),
            )
            left, right = st.columns(2)
            lower = left.number_input(
                "Limite basse", value=rule.lower if rule else None, format="%.6g"
            )
            upper = right.number_input(
                "Limite haute", value=rule.upper if rule else None, format="%.6g"
            )
            apply = st.form_submit_button("Appliquer la règle")
        if apply:
            replacement = ControlLimit(
                name=rule_name.strip(), signal=signal, severity=severity, lower=lower, upper=upper
            )
            rules = [r for r in view.limits if r.name != edit] + [replacement]
            changed = view.model_dump()
            changed.update(limits=rules, panels=panels)
            st.session_state[state] = MonitoringView.model_validate(changed)
            st.rerun()
        if edit and st.button("Retirer la règle", key=f"{key}_drop_rule"):
            st.session_state[state] = view.model_copy(
                update={"limits": [r for r in view.limits if r.name != edit], "panels": panels}
            )
            st.rerun()
    if st.button("Enregistrer la vue", key=f"{key}_save"):
        view = view.model_copy(update={"panels": panels})
        save_monitoring(root, view)
        st.session_state[state] = view
        st.success(f"Vue enregistrée · {view.name}")


def _history_chart(
    signals: list[str],
    view: MonitoringView,
    read: MonitoringReadings,
    rows: pd.Index,
    label: str,
    key: str,
) -> None:
    fig = go.Figure()
    for channel in signals:
        fig.add_scattergl(
            x=read.order.loc[rows],
            y=read.values.loc[rows, channel],
            name=channel,
            mode="lines+markers" if len(rows) < 100 else "lines",
            connectgaps=False,
        )
    for rule in view.limits:
        if rule.signal in signals:
            for limit in (rule.lower, rule.upper):
                if limit is not None:
                    fig.add_hline(
                        y=limit, line_dash="dash", line_color="#a65131", annotation_text=rule.name
                    )
    fig.update_layout(
        height=285,
        margin={"t": 32, "l": 12, "r": 20, "b": 10},
        xaxis_title=label,
        yaxis_title=signals[0],
        legend={"orientation": "h"},
    )
    if pd.api.types.is_datetime64_any_dtype(read.order):
        fig.update_xaxes(type="date")
    display_plotly(fig, width="stretch", key=key)


def _diagnose(
    read: MonitoringReadings,
    frame: pd.DataFrame,
    rows: pd.Index,
    key: str,
    suggested: int | None,
    indicator_hint: str | None,
) -> None:
    projection = read.pca
    if projection is None:
        return
    valid = rows[rows.isin(projection.indicators.index)]
    if not len(valid):
        return
    with st.expander("Contributions des variables à la déviation", expanded=suggested is not None):
        choices = ["T²", "SPE"]
        indicator = st.radio(
            "Indicateur à expliquer",
            choices,
            index=int(indicator_hint == "SPE"),
            horizontal=True,
            key=f"{key}_indicator_{indicator_hint}",
        )
        mode = st.radio(
            "Contributions",
            ["Une observation", "Moyenne de la fenêtre"],
            horizontal=True,
            key=f"{key}_cmode",
        )
        values = projection.t2_contributions if indicator == "T²" else projection.spe_contributions
        if indicator == "T²" and st.checkbox("Contributions signées à T²", key=f"{key}_signed"):
            values = projection.signed_t2
            st.caption(
                "La somme des carrés des contributions signées donne T² pour chaque observation."
            )
        if mode == "Une observation":
            default = suggested if suggested in valid else valid[-1]
            selected = st.selectbox(
                "Observation à diagnostiquer",
                valid.tolist(),
                index=valid.get_loc(default),
                format_func=lambda r: f"{read.order.loc[r]} · ligne {r + 1}",
                key=f"{key}_diag_{suggested}",
            )
            contributions = values.loc[selected]
            details = pd.DataFrame(
                {
                    "Contribution": contributions,
                    "Mesure centrée-réduite": projection.standardized.loc[selected],
                }
            )
        else:
            contributions = values.loc[valid].mean()
            details = pd.DataFrame(
                {
                    "Contribution moyenne": contributions,
                    "Mesure centrée-réduite moyenne": projection.standardized.loc[valid].mean(),
                }
            )
        sort = contributions.abs().sort_values(ascending=False).index.tolist()
        fig = go.Figure(go.Bar(x=sort, y=contributions.loc[sort], marker_color="#356b92"))
        fig.update_layout(
            xaxis_title="Variable",
            yaxis_title=f"Contribution à {indicator}",
            margin={"t": 12},
            height=330,
        )
        fig.update_xaxes(type="category")
        display_plotly(fig, width="stretch", key=f"{key}_contrib_{indicator}")
        st.dataframe(
            details.loc[sort].rename_axis("Variable").reset_index(),
            hide_index=True,
            width="stretch",
        )
        variable = st.selectbox("Évolution de la variable contributrice", sort, key=f"{key}_detail")
        trace = go.Figure(
            go.Scattergl(
                x=read.order.loc[rows],
                y=frame.loc[rows, variable],
                mode="lines+markers" if len(rows) < 100 else "lines",
                name=variable,
            )
        )
        if mode == "Une observation":
            trace.add_scatter(
                x=[read.order.loc[selected]],
                y=[frame.at[selected, variable]],
                mode="markers",
                name="Observation examinée",
                marker={"size": 12, "color": "#b84f28"},
            )
        trace.update_layout(
            xaxis_title="Temps"
            if pd.api.types.is_datetime64_any_dtype(read.order)
            else "Observation",
            yaxis_title=variable,
            margin={"t": 15},
            height=245,
        )
        if pd.api.types.is_datetime64_any_dtype(read.order):
            trace.update_xaxes(type="date")
        display_plotly(trace, width="stretch", key=f"{key}_detail_chart_{variable}")


def _display(
    view: MonitoringView,
    frame: pd.DataFrame,
    key: str,
    *,
    live: bool,
) -> None:
    read = evaluate_monitoring(view, frame)
    if not len(read.order):
        st.info("La source ne contient aucune observation avec un axe de surveillance valide.")
        return
    label = "Temps (UTC)" if read.utc else "Temps" if view.clock else "Observation"
    st.caption(
        f"{len(read.order):,} observations disponibles · "
        f"{read.order.iloc[0]} — {read.order.iloc[-1]}"
    )
    if read.invalid_times:
        st.caption(f"{read.invalid_times:,} lignes sans horodatage lisible.")
    rows = read.order.index if live else _range(read.order, view.clock, key, reference=False)
    if not len(rows):
        st.info("Aucune observation dans cette fenêtre.")
        return
    if view.pca is not None:
        valid = int(read.values.loc[rows, "T²"].count())
        st.caption(f"ACP · {valid:,} observations évaluées sur {len(rows):,} dans cette fenêtre.")
    window = rows
    pca_rules = [r for r in view.limits if r.signal in {"T²", "SPE"}]
    if st.checkbox(
        "Tracer uniquement les observations dans les limites de l’ACP",
        disabled=not pca_rules,
        key=f"{key}_filter",
    ):
        mask = pd.Series(True, index=rows)
        for rule in pca_rules:
            values = read.values.loc[rows, rule.signal]
            mask &= values.notna()
            if rule.lower is not None:
                mask &= values.ge(rule.lower)
            if rule.upper is not None:
                mask &= values.le(rule.upper)
        rows = rows[mask]
        st.caption(f"{len(rows):,} observations retenues pour les graphiques de tendance.")
    suggestions: int | None = None
    indicator_hint: str | None = None
    segment = MonitoringReadings(
        read.values.loc[window], read.order.loc[window], read.pca, 0, read.utc
    )
    episodes = alarm_episodes(segment, view.limits)
    st.markdown("#### Alarmes de la fenêtre")
    if not len(episodes):
        st.caption("Aucun dépassement des limites configurées dans la fenêtre affichée.")
    else:
        counts = episodes["Niveau"].value_counts()
        st.caption(
            f"Épisodes d’alarme · {counts.get('Alarme', 0)}   |   "
            f"Épisodes d’avertissement · {counts.get('Avertissement', 0)}"
        )
        st.dataframe(episodes.drop(columns="Ligne"), hide_index=True, width="stretch", height=200)
        event = st.selectbox(
            "Examiner une alarme",
            [None, *episodes.index],
            format_func=lambda n: (
                "Choisir un épisode"
                if n is None
                else f"{episodes.at[n, 'Règle']} · {episodes.at[n, 'Début']}"
            ),
            key=f"{key}_episode",
        )
        if event is not None:
            suggestions = int(episodes.at[event, "Ligne"])
            indicator_hint = str(episodes.at[event, "Signal"])
            st.caption(
                f"Observation extrême de l’épisode · {episodes.at[event, 'Instant extrême']}"
            )
    paired = {predicted_signal(m): measured_signal(m.target) for m in view.predictions}
    measured_pairs = {v for k, v in paired.items() if k in view.panels}
    for signal in view.panels:
        if signal in measured_pairs:
            continue
        signals = [signal, paired[signal]] if signal in paired else [signal]
        st.markdown(f"#### {signal}")
        _history_chart(signals, view, read, rows, label, f"{key}_chart_{signal}")
        if signal in paired:
            st.caption(
                f"{read.values.loc[rows, signal].count():,} prévisions · "
                f"{read.values.loc[rows, paired[signal]].count():,} valeurs mesurées"
            )
    _diagnose(read, frame, window, key, suggestions, indicator_hint)


def _playback(
    frame: pd.DataFrame, view: MonitoringView, key: str, interval: int, increment: int, window: int
) -> pd.DataFrame:
    ordered, _, _ = ordered_readings(frame, view.clock)
    if len(ordered) <= 1:
        return ordered
    position_key = f"{key}_position"
    tick_key = f"{key}_tick"
    now = time.monotonic()
    if position_key not in st.session_state:
        st.session_state[position_key] = 1
    position = min(int(st.session_state[position_key]), len(ordered))
    if interval and now - st.session_state.get(tick_key, now) >= interval * 0.9:
        position = min(position + increment, len(ordered))
        st.session_state[tick_key] = now
    if not interval or tick_key not in st.session_state:
        st.session_state[tick_key] = now
    st.session_state[position_key] = position
    end = st.slider("Dernière observation simulée", 1, len(ordered), key=position_key)
    st.caption(f"Observations {max(1, end - window + 1):,} à {end:,} sur {len(ordered):,}.")
    return ordered.iloc[max(0, end - window) : end]


def render_monitoring(
    root: Path,
    frame: pd.DataFrame,
    *,
    source_key: str,
    live_loader: Callable[[], pd.DataFrame] | None = None,
    source_rows: pd.Index | None = None,
    selected_rows: Collection[int] = (),
    mode: str | None = None,
) -> None:
    standalone = mode is None
    if standalone:
        st.subheader("Surveillance de procédé")
    key = f"monitor_{source_key}"
    source = frame.reset_index(drop=True)
    visible = source if source_rows is None else source.iloc[source_rows]
    try:
        if mode is None:
            mode = st.radio(
                "Espace de surveillance",
                ["Concevoir une vue", "Démarrer une vue", "Référence de fonctionnement sain"],
                horizontal=True,
                key=f"{key}_workspace",
            )
        if mode == "Référence de fonctionnement sain":
            from maintenance_view import render_maintenance

            render_maintenance(source, visible.index, key=key, show_title=standalone)
            return
        views = {v.name: v for v in saved_monitoring(root)}
        if mode == "Concevoir une vue":
            drafts = f"{key}_draft"
            with st.expander(
                "Créer une vue à partir des modèles", expanded=drafts not in st.session_state
            ):
                result = _designer(source, visible, key, selected_rows)
                if result is not None:
                    st.session_state[drafts] = result
                    st.session_state.pop(f"{key}_panels", None)
            with st.expander("Reprendre une vue enregistrée ou importer une vue JSON"):
                origin = st.selectbox("Vue à modifier", [None, *views], key=f"{key}_resume")
                uploaded = st.file_uploader(
                    "Vue de surveillance (JSON)", type="json", key=f"{key}_view_upload"
                )
                if st.button(
                    "Charger la configuration", disabled=not (origin or uploaded), key=f"{key}_load"
                ):
                    st.session_state[drafts] = (
                        MonitoringView.model_validate_json(uploaded.getvalue())
                        if uploaded
                        else views[origin]
                    )
                    st.session_state.pop(f"{key}_panels", None)
                    st.rerun()
            if drafts in st.session_state:
                _edit_view(st.session_state[drafts], root, key)
            return
        if not views:
            st.info("Enregistrez une configuration dans « Concevoir une vue ».")
            return
        name = st.selectbox("Vue enregistrée", list(views), key=f"{key}_run_view")
        view = views[name]
        st.download_button(
            "Exporter la vue et ses modèles (JSON)",
            view.model_dump_json(indent=2),
            "surveillance.json",
            "application/json",
        )
        options = ["Relecture des données", "Simulation historique"] + (
            ["Actualisation SQLite"] if live_loader else []
        )
        running_mode = st.radio("Mode de lecture", options, horizontal=True, key=f"{key}_run_mode")
        live = running_mode == "Actualisation SQLite"
        playback = running_mode == "Simulation historique"
        increment, window = 1, 120
        if live:
            seconds = st.number_input("Actualisation (secondes)", 5, 3600, 60, key=f"{key}_refresh")
            st.caption(
                "La base est relue tant que cette vue est ouverte. "
                "La fenêtre suit la dernière mesure disponible."
            )
        elif playback:
            window = st.number_input(
                "Observations dans la fenêtre simulée", 1, 100_000, 120, key=f"{key}_history_length"
            )
            automatic = st.toggle("Avancement automatique", key=f"{key}_auto")
            seconds = (
                st.number_input("Cadence de simulation (secondes)", 1, 600, 5, key=f"{key}_cadence")
                if automatic
                else 0
            )
            increment = (
                st.number_input("Observations par pas", 1, 100_000, 1, key=f"{key}_stride")
                if automatic
                else 1
            )
        else:
            seconds = 0
        run = st.toggle("Démarrer la surveillance", key=f"{key}_run_{name}_{live}")
        if not run:
            return

        if view.diagram is not None:
            with st.expander("Schéma du procédé", expanded=True):
                st.image(view.diagram, width="stretch")

        @st.fragment(run_every=timedelta(seconds=seconds) if seconds else None)
        def dashboard() -> None:
            try:
                current = live_loader().reset_index(drop=True) if live and live_loader else visible
                display_key = f"{key}_{name}_{running_mode}"
                if playback:
                    current = _playback(current, view, display_key, seconds, increment, window)
                _display(view, current, display_key, live=live or playback)
            except _ERRORS as exc:
                st.error(str(exc))

        dashboard()
    except _ERRORS as exc:
        st.error(str(exc))
