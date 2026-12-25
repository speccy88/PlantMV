# ruff: noqa: RUF001
"""Streamlit controls for comparing direct forecasts with delayed process measurements."""

from __future__ import annotations

from importlib.util import find_spec

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.process_forecast import (
    TARGET_ONLY,
    WITH_PROCESS,
    DirectMethod,
    ProcessForecastResult,
    ProcessForecastSettings,
    TimestampConvention,
    compare_process_forecasts,
)
from plantmv_ui import st
from plot_view import display_plotly


def _integers(text: str) -> list[int]:
    try:
        return [int(part.strip()) for part in text.split(",")]
    except ValueError as exc:
        raise ValueError("Séparez les nombres entiers par des virgules.") from exc


def _outputs(result: ProcessForecastResult, cfg: ProcessForecastSettings, key: str) -> None:
    scores, rows = result.metrics, result.predictions
    evaluated = not scores.empty
    if evaluated:
        st.markdown("#### Erreurs par horizon et par période")
        st.caption(
            "Une ligne du tableau correspond à la même population d’origines pour chaque méthode. "
            "Le gain de MAE est la MAE du modèle sur la cible seule moins sa MAE avec le procédé. "
            "Un gain positif indique que les mesures du procédé ont réduit l’erreur."
        )
        st.dataframe(scores, hide_index=True, width="stretch")
    else:
        st.markdown("#### Prévisions directes après le dernier relevé")
        st.dataframe(
            rows.drop(columns=["Mesuré", "Ligne cible", "Erreur (prévu − mesuré)"]),
            hide_index=True,
            width="stretch",
        )
    if evaluated:
        controls = st.columns(3)
        blocks = rows["Période"].unique().tolist()
        phase = controls[0].selectbox(
            "Période du graphique direct", blocks, index=len(blocks) - 1, key=key + "block"
        )
        horizon = controls[1].selectbox(
            "Horizon du graphique direct (pas)", sorted(cfg.horizons), key=key + "h"
        )
        method = controls[2].selectbox(
            "Méthode du graphique direct", cfg.methods, key=key + "model"
        )
        chosen = rows[(rows["Période"] == phase) & (rows["Horizon"] == horizon)]
        reference = chosen[chosen["Méthode"] == "Persistance"]
        chart = go.Figure()
        chart.add_scattergl(
            x=reference["Date cible"], y=reference["Mesuré"], mode="lines+markers", name="Mesuré"
        )
        chart.add_scattergl(
            x=reference["Date cible"], y=reference["Prévu"], mode="lines", name="Persistance"
        )
        for label in (TARGET_ONLY, WITH_PROCESS):
            series = chosen[(chosen["Méthode"] == method) & (chosen["Information"] == label)]
            chart.add_scattergl(
                x=series["Date cible"], y=series["Prévu"], mode="lines", name=f"{method} · {label}"
            )
        chart.update_layout(
            xaxis_title="Date cible", yaxis_title=cfg.target, hovermode="x unified", height=350
        )
        display_plotly(chart, key=key + "plot")
    st.caption(
        f"Cadence · {result.cadence}. MAE, RMSE et biais en unités de {cfg.target}. "
        f"Le MASE divise la MAE par l’écart absolu moyen à {cfg.seasonal_period} pas "
        "sur les mesures publiées de l’apprentissage."
    )
    with st.expander("Périodes et disponibilité des entrées"):
        st.dataframe(result.folds, hide_index=True, width="stretch")
        st.dataframe(result.features, hide_index=True, width="stretch")
    with st.expander(
        "Exporter la comparaison directe" if evaluated else "Exporter les prévisions directes"
    ):
        st.download_button(
            "Télécharger les prévisions directes (CSV)",
            rows.to_csv(index=False).encode("utf-8-sig"),
            file_name="previsions-directes.csv",
            mime="text/csv",
            key=key + "rows",
        )
        if evaluated:
            st.download_button(
                "Télécharger les erreurs directes (CSV)",
                scores.to_csv(index=False).encode("utf-8-sig"),
                file_name="erreurs-directes.csv",
                mime="text/csv",
                key=key + "metrics",
            )
        st.download_button(
            "Télécharger la configuration directe (JSON)",
            cfg.model_dump_json(indent=2),
            file_name="configuration-previsions-directes.json",
            mime="application/json",
            key=key + "config",
        )


def render_process_forecast(
    frame: pd.DataFrame, rows: pd.Index, dates: list[str], signature: str, key: str
) -> None:
    key = f"direct_{key}_"
    numeric = [
        c
        for c in frame.select_dtypes(include="number")
        if not pd.api.types.is_bool_dtype(frame[c]) and not pd.api.types.is_complex_dtype(frame[c])
    ]
    if len(numeric) < 2 or not dates:
        st.info(
            "La comparaison nécessite une colonne de dates et au moins deux mesures numériques."
        )
        return
    st.caption(
        "Chaque modèle prévoit directement la cible à un horizon donné. Les mesures de procédé "
        "et leurs moyennes sont prises dans l’historique déjà publié à l’origine de la prévision."
    )
    a, b = st.columns(2)
    default = next((n for n in ("Y_MW", "FIC_steam") if n in numeric), numeric[0])
    target = a.selectbox(
        "Cible à prévoir", numeric, index=numeric.index(default), key=key + "target"
    )
    clock = b.selectbox("Horodatage du procédé", dates, key=key + "clock")
    predictors = st.multiselect(
        "Variables de procédé",
        [c for c in numeric if c != target],
        key=key + "predictors",
        help="Choisissez les mesures disponibles en exploitation. Écartez les copies de la cible "
        "et les variables calculées à partir de valeurs futures.",
    )
    roles: dict[str, TimestampConvention] = {
        "Instant de mesure": "instant",
        "Début de l’intervalle": "start",
        "Fin de l’intervalle": "end",
    }
    role = st.selectbox(
        "Convention d’horodatage",
        list(roles),
        key=key + "stamp",
        help="Un agrégat horodaté au début devient disponible à la fin de son intervalle, "
        "augmentée du délai de publication.",
    )
    a, b, c = st.columns(3)
    lag = a.text_input(
        "Retards historiques (pas)",
        "0, 1",
        key=key + "lag",
        help="Le retard 0 utilise la dernière mesure publiée de chaque variable.",
    )
    horizon = b.text_input("Horizons directs (pas)", "1, 6, 24", key=key + "horizons")
    window = c.number_input(
        "Fenêtre de moyenne historique (pas)",
        min_value=1,
        value=1,
        key=key + "rolling",
        help="Une valeur supérieure à 1 ajoute une moyenne mobile terminée à la dernière mesure "
        "publiée de chaque variable.",
    )
    delays = {}
    with st.expander("Délais de publication"):
        st.caption(
            "Le délai en minutes s’ajoute à l’instant de mesure ou à la fin de l’intervalle. "
            "Une mesure publiée à 10 h 05 est disponible dès 10 h 05."
        )
        cols = st.columns(3)
        for i, signal in enumerate([target, *predictors]):
            delays[signal] = cols[i % 3].number_input(
                f"Délai de publication · {signal} (min)",
                min_value=0.0,
                value=0.0,
                step=1.0,
                key=f"{key}delay_{signal}",
            )
    calendar = st.checkbox(
        "Inclure le calendrier connu à la date cible",
        key=key + "calendar",
        help="Les deux régressions incluent les cycles quotidien et hebdomadaire à la date cible.",
    )
    calendar_timezone = "UTC"
    if calendar:
        source_zone = getattr(frame[clock].dtype, "tz", None)
        calendar_timezone = st.text_input(
            "Fuseau du calendrier (dates avec fuseau)",
            value=str(source_zone or "UTC"),
            key=key + "calendar_timezone",
            help="Zone IANA, par exemple America/Toronto. "
            "Les dates sans fuseau conservent leur heure civile.",
        )
    methods: list[DirectMethod] = ["OLS", "PLS", "Ridge", "Elastic Net"]
    if find_spec("xgboost") is not None:
        methods.append("XGBoost")
    else:
        st.caption("XGBoost est disponible avec l’extension xgboost de PlantMV.")
    chosen = st.multiselect(
        "Méthodes de régression directe", methods, default=["OLS", "Ridge"], key=key + "methods"
    )
    with st.expander("Paramètres des régressions"):
        params = st.columns(3)
        pls = params[0].number_input(
            "Composantes PLS directes",
            min_value=1,
            value=2,
            key=key + "pls",
            help="Le nombre de composantes est borné par le rang des entrées d’apprentissage.",
        )
        alpha = params[1].number_input(
            "Pénalité Ridge et Elastic Net",
            min_value=0.000001,
            value=0.1,
            format="%.6f",
            key=key + "alpha",
        )
        ratio = params[2].number_input(
            "Part L1 de la pénalité Elastic Net",
            min_value=0.01,
            max_value=1.0,
            value=0.5,
            key=key + "ratio",
        )
        st.caption(
            "Les régressions linéaires standardisent X et Y sur l’apprentissage de chaque pli. "
            "XGBoost utilise 100 arbres, une profondeur maximale de 3, "
            "un taux d’apprentissage de 0,05 et la graine 42."
        )
    with st.expander("Découpage chronologique direct"):
        split = st.radio(
            "Définir les périodes",
            ["Fractions de la série", "Dates de coupure"],
            horizontal=True,
            key=key + "split",
        )
        starts = []
        test_date = None
        test_end = None
        val = 20
        test = 20
        folds = 1
        if split == "Dates de coupure":
            a, b = st.columns(2)
            explicit = a.text_input(
                "Débuts des plis de validation",
                key=key + "bounds",
                placeholder="2025-07-01, 2025-08-01, 2025-09-01",
            )
            starts = [part.strip() for part in explicit.split(",") if part.strip()]
            test_date = (
                b.text_input(
                    "Début du test final", key=key + "test_date", placeholder="2025-10-01"
                ).strip()
                or None
            )
            test_end = (
                st.text_input(
                    "Fin exclusive du test direct (facultatif)",
                    key=key + "test_end",
                    placeholder="2026-01-01",
                ).strip()
                or None
            )
            st.caption(
                "Saisissez les dates des mesures ou des fins d’intervalle. "
                "Pour des dates avec fuseau, précisez le décalage ou saisissez en UTC."
            )
        else:
            a, b, c = st.columns(3)
            val = a.number_input("Validation directe (%)", 1, 90, 20, key=key + "val")
            test = b.number_input("Test direct (%)", 1, 90, 20, key=key + "test")
            folds = c.number_input("Plis de validation successifs", 1, 12, 1, key=key + "folds")
        seasonal_period = st.number_input(
            "Période saisonnière du MASE direct (pas)", min_value=1, value=24, key=key + "season"
        )
        st.caption(
            "L’apprentissage s’étend à chaque pli. Le test emploie uniquement les cibles publiées "
            "avant le bloc. Les poids restent fixes durant le bloc."
        )
    if not predictors or not chosen:
        st.info("Choisissez au moins une variable de procédé et une méthode de régression.")
        return
    try:
        if split == "Dates de coupure" and (not starts or not test_date):
            raise ValueError("Renseignez le début de chaque pli de validation et du test final.")
        cfg = ProcessForecastSettings(
            target=target,
            clock=clock,
            predictors=predictors,
            lags=_integers(lag),
            horizons=_integers(horizon),
            stamp=roles[role],
            calendar=calendar,
            calendar_timezone=calendar_timezone,
            delay_minutes=delays,
            rolling_window=window,
            methods=chosen,
            pls_components=pls,
            alpha=alpha,
            l1_ratio=ratio,
            validation_fraction=val / 100,
            test_fraction=test / 100,
            validation_folds=folds,
            validation_dates=starts,
            test_date=test_date,
            test_end=test_end,
            seasonal_period=seasonal_period,
        )
    except ValueError as exc:
        st.info(str(exc))
        return
    a, b = st.columns(2)
    evaluate = a.button("Comparer les prévisions directes", key=key + "compare")
    project = b.button("Prévoir avec les historiques disponibles", key=key + "future")
    fingerprint = (signature, cfg.model_dump_json())
    if evaluate or project:
        st.session_state.pop(key + "result", None)
        try:
            with st.spinner("Ajustement des régressions par horizon…"):
                result = compare_process_forecasts(frame, cfg, rows, future=project)
        except (PlantEnergyModelerError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
            st.error(str(exc))
        else:
            st.session_state[key + "result"] = (fingerprint, result)
    saved = st.session_state.get(key + "result")
    if saved and saved[0] == fingerprint:
        _outputs(saved[1], cfg, key)
