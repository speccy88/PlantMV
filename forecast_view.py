# ruff: noqa: RUF001
"""Forecast evaluation and projections from the last observation on a predictive worksheet."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plant_energy_modeler.chronos_forecast import (
    CHRONOS_CONTEXT_LIMIT,
    CHRONOS_HORIZON_LIMIT,
    CHRONOS_MODEL_ID,
    load_chronos,
)
from plant_energy_modeler.chronos_tuning import ChronosTuningSettings
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.forecasting import (
    ForecastResult,
    ForecastSettings,
    ForecastTrainingAudit,
    Predictor,
    evaluate_forecast,
    forecast_next,
)
from plant_energy_modeler.timebase import display_timestamps
from plantmv_ui import st
from plot_view import display_plotly

_BASE = "Chronos T5 Tiny"
_TUNED = "Chronos T5 Tiny ajusté"
_BOLT = "Chronos-Bolt Tiny"
_TTM = "Granite TTM R2"
_TTM_TUNED = "Granite TTM R2 ajusté"
_SEASONAL = "Persistance saisonnière"
_RIDGE = "Régression Ridge sur retards"
_ELASTIC = "Régression Elastic Net sur retards"
_TUNED_BASES = {_TUNED: _BASE, _TTM_TUNED: _TTM}
_METHODS = {
    "Persistance": "persistence",
    _SEASONAL: "seasonal_naive",
    _RIDGE: "ridge",
    _ELASTIC: "elastic_net",
    "Réseau GRU": "gru",
    _BASE: "foundation",
    _BOLT: "bolt",
    _TUNED: "foundation_tuned",
    _TTM: "ttm",
    _TTM_TUNED: "ttm_tuned",
}


def _tuning_controls(key: str, seed: int, base: str) -> ChronosTuningSettings:
    family = "Chronos" if base == _BASE else "TTM"
    if base == _TTM:
        key = f"ttm_{key}"
    with st.expander(f"Paramètres de l’ajustement {family}", expanded=True):
        layers = (
            "TTM ajuste son décodeur et sa tête de prévision sur les fenêtres de la cible."
            if base == _TTM
            else "Chronos ajuste ses poids préentraînés sur les fenêtres de la cible."
        )
        st.caption(f"{layers} Le budget limite le nombre de fenêtres utilisées à chaque époque.")
        a, b, c = st.columns(3)
        epochs = a.number_input(f"Époques {family}", 1, 10, 2, key=f"forecast_tune_epochs_{key}")
        rate = b.number_input(
            f"Taux d’apprentissage {family}",
            0.000001,
            0.001,
            value=0.0001,
            step=0.000001,
            format="%.6f",
            key=f"forecast_tune_lr_{key}",
        )
        budget = c.number_input(
            "Fenêtres d’apprentissage maximales" + (" TTM" if base == _TTM else ""),
            1,
            512,
            64,
            key=f"forecast_tune_budget_{key}",
        )
    return ChronosTuningSettings(seed=seed, epochs=epochs, learning_rate=rate, max_windows=budget)


def _show_training(
    audit: ForecastTrainingAudit, summary, base: str, *, evaluation: bool, utc: bool
) -> None:
    zone = " UTC" if utc else ""
    phase = "évaluation" if evaluation else "prévision future"
    family = "Chronos" if base == _BASE else "TTM"
    st.markdown(f"#### Bilan de l’ajustement {family} · {phase}")
    st.caption(
        f"Premier contexte · {audit.first_context_time}{zone} · Dernière cible d’apprentissage · "
        f"{audit.last_label_time}{zone}. Les fenêtres sont réparties sur l’historique admissible."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Fenêtres admissibles": audit.eligible_windows,
                    "Fenêtres utilisées": audit.used_windows,
                    "Époques": summary.epochs,
                    "Mises à jour": summary.updates,
                    "Taux d’apprentissage": summary.learning_rate,
                    "Perte initiale": summary.initial_loss,
                    "Perte finale": summary.final_loss,
                }
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    loss = (
        "des entropies croisées moyennes"
        if base == _BASE
        else "des erreurs quadratiques moyennes dans l’unité de la cible au carré"
    )
    st.caption(
        f"Les pertes sont {loss}, calculées sur les mêmes fenêtres d’apprentissage avant et "
        "après l’ajustement. Le test mesure les erreurs de prévision."
    )


def _horizons(text: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in text.split(",")]
    except ValueError as exc:
        raise ValueError("Saisissez des horizons entiers séparés par des virgules.") from exc
    if not values or min(values) <= 0 or len(set(values)) != len(values):
        raise ValueError("Les horizons doivent être des nombres de pas positifs et distincts.")
    return sorted(values)


@dataclass(frozen=True)
class _BaseModel:
    family: str
    repo: str
    min_context: int
    max_context: int
    max_horizon: int
    load: Callable[..., Predictor]

    def limits(self) -> str:
        context = (
            f"exactement {self.max_context} observations"
            if self.min_context == self.max_context
            else f"de {self.min_context} à {self.max_context} observations"
        )
        return f"{self.family} utilise {context} pour prévoir de 1 à {self.max_horizon} pas."


def _base_info(base: str) -> _BaseModel:
    if base == _TTM:
        from plant_energy_modeler.granite_forecast import (
            GRANITE_CONTEXT_LENGTH,
            GRANITE_HORIZON_LIMIT,
            GRANITE_MODEL_ID,
            load_granite,
        )

        return _BaseModel(
            "TTM",
            GRANITE_MODEL_ID,
            GRANITE_CONTEXT_LENGTH,
            GRANITE_CONTEXT_LENGTH,
            GRANITE_HORIZON_LIMIT,
            load_granite,
        )
    if base == _BOLT:
        from plant_energy_modeler.chronos_bolt import (
            BOLT_CONTEXT_LIMIT,
            BOLT_HORIZON_LIMIT,
            BOLT_MODEL_ID,
            load_bolt,
        )

        return _BaseModel(
            "Chronos-Bolt", BOLT_MODEL_ID, 1, BOLT_CONTEXT_LIMIT, BOLT_HORIZON_LIMIT, load_bolt
        )
    return _BaseModel(
        "Chronos", CHRONOS_MODEL_ID, 1, CHRONOS_CONTEXT_LIMIT, CHRONOS_HORIZON_LIMIT, load_chronos
    )


def _base_model(info: _BaseModel, cache: str, seed: int, *, download: bool = False) -> Predictor:
    cache_key = f"_forecast_{info.family.lower()}_cpu"
    cached = st.session_state.get(cache_key)
    stamp = (cache, seed)
    if not download and cached is not None and cached[0] == stamp:
        return cached[1]
    model = info.load(
        cache_dir=Path(cache).expanduser() if cache else None, offline=not download, seed=seed
    )
    st.session_state[cache_key] = (stamp, model)
    return model


def _foundation_controls(key: str, seed: int, base: str, context_key: str) -> str:
    info = _base_info(base)
    family = info.family
    title = f"Modèle Hugging Face · {base}" if base != _BASE else "Modèle Hugging Face"
    key_part = f"{family.lower()}_" if base != _BASE else ""
    with st.expander(title, expanded=True):
        st.caption(
            f"{info.limits()} Le calcul utilise le CPU et les poids "
            f"de {info.repo} dans le cache local."
        )
        if base == _BOLT:
            st.caption(
                "Chronos-Bolt prévoit la médiane à chaque horizon avec ses poids préentraînés."
            )
        if base == _TTM and st.session_state[context_key] != info.max_context:
            st.button(
                f"Utiliser un contexte de {info.max_context} pas",
                key=f"forecast_ttm_context_{key}",
                on_click=st.session_state.__setitem__,
                args=(context_key, info.max_context),
                help="Applique cette longueur à toutes les méthodes de la comparaison.",
            )
        cache_label = family if base != _BASE else "Hugging Face"
        cache = st.text_input(
            f"Dossier du cache {cache_label} (facultatif)",
            key=f"forecast_{key_part}cache_{key}" if key_part else f"forecast_hf_cache_{key}",
            placeholder="Cache Hugging Face de cette installation",
        ).strip()
        if find_spec("tsfm_public" if base == _TTM else "chronos") is None:
            extra = "ttm" if base == _TTM else "huggingface"
            st.info(f"Activez {family} avec `uv sync --extra ui --extra {extra}`.")
        if st.button(
            f"Télécharger {family} depuis Hugging Face",
            key=f"forecast_{key_part}fetch_{key}",
        ):
            try:
                with st.spinner("Téléchargement et chargement des poids…"):
                    _base_model(info, cache, seed, download=True)
            except (RuntimeError, OSError, ValueError, ImportError) as exc:
                st.error(str(exc))
            else:
                affected = {
                    base,
                    *(adjusted for adjusted, original in _TUNED_BASES.items() if original == base),
                }
                for run in ("test", "future"):
                    result_key = f"forecast_result_{run}_{key}"
                    saved = st.session_state.get(result_key)
                    if saved is not None and affected.intersection(saved[2]):
                        st.session_state.pop(result_key)
                st.success(
                    f"{family} est disponible dans le cache local. "
                    "Lancez l’évaluation ou la prévision."
                )
    return cache


def _table(result: pd.DataFrame, key: str, *, name: str, label: str) -> None:
    st.download_button(
        label, result.to_csv(index=False).encode("utf-8-sig"), name, "text/csv", key=key
    )


def _evaluation(results: dict[str, ForecastResult], key: str) -> None:
    reference = next(iter(results.values()))
    identifiers = ["Horizon", "Ligne origine", "Ligne cible"]
    if any(
        not r.predictions[identifiers].equals(reference.predictions[identifiers])
        for r in results.values()
    ):
        st.error(
            "Les modèles utilisent des origines différentes. Vérifiez le périmètre de comparaison."
        )
        return
    st.markdown("#### Évaluation sur les mesures de test")
    utc = " UTC" if reference.utc else ""
    end = (
        f" · Fin exclue · {reference.evaluation_end}{utc}"
        if reference.evaluation_end is not None
        else ""
    )
    st.caption(
        f"Début du test · {reference.cutoff}{utc}{end} · Pas de temps · {reference.cadence} · "
        f"Origines d’apprentissage · {reference.train_origins} · "
        f"Origines de test · {reference.test_origins}."
    )
    metrics = pd.concat(
        [r.metrics.assign(Méthode=m) for m, r in results.items()], ignore_index=True
    )
    metrics = metrics[["Méthode", *reference.metrics.columns]]
    st.dataframe(metrics, hide_index=True, width="stretch")
    gain_tables = []
    for adjusted, base in _TUNED_BASES.items():
        if adjusted not in results or base not in results:
            continue
        before = results[base].metrics.set_index("Horizon")
        after = results[adjusted].metrics.set_index("Horizon")
        gains = (before[["MAE", "RMSE"]] - after[["MAE", "RMSE"]]).rename(
            columns={"MAE": "Gain de MAE", "RMSE": "Gain de RMSE"}
        )
        gain_tables.append(gains.reset_index().assign(Méthode=adjusted))
    if gain_tables:
        gains = pd.concat(gain_tables, ignore_index=True)
        st.markdown("#### Écart d’erreur après ajustement")
        st.dataframe(
            gains[["Méthode", "Horizon", "Gain de MAE", "Gain de RMSE"]],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Chaque gain est l’erreur du modèle de base moins celle du modèle ajusté, dans "
            "l’unité de la cible. Un gain positif indique une erreur plus faible après ajustement."
        )
        metrics = metrics.merge(
            gains, on=["Méthode", "Horizon"], how="left", validate="many_to_one"
        )
    st.caption(
        "MAE, RMSE et 95ᵉ centile de l’erreur absolue sont exprimés dans l’unité de la cible. "
        "Le biais est la moyenne de la mesure moins la prévision. "
        "La persistance reprend la valeur observée à l’origine."
    )
    scale = reference.mase_scale
    period = reference.settings.seasonal_period
    if scale is not None and np.isfinite(scale) and scale > 0:
        st.caption(
            f"La MASE divise la MAE de test par l’écart absolu moyen entre mesures espacées de "
            f"{period} pas dans l’apprentissage "
            f"({reference.mase_pairs} paires, échelle {scale:.5g})."
        )
    else:
        st.caption(
            f"MASE indisponible. À {period} pas, l’apprentissage fournit {reference.mase_pairs} "
            "paires et ne permet pas d’établir une échelle saisonnière strictement positive."
        )
    horizon = st.selectbox(
        "Horizon affiché (pas)", reference.settings.horizons, key=f"forecast_plot_h_{key}"
    )
    dates = reference.predictions.loc[reference.predictions["Horizon"].eq(horizon)]
    figure = go.Figure()
    x = dates["Date cible"]
    figure.add_scattergl(x=x, y=dates["Mesuré"], mode="lines+markers", name="Mesure")
    if "Persistance" not in results:
        figure.add_scattergl(
            x=x, y=dates["Persistance"], mode="lines", name="Persistance", line={"dash": "dot"}
        )
    parts = []
    for method, result in results.items():
        observed = result.predictions.loc[result.predictions["Horizon"].eq(horizon)]
        figure.add_scattergl(
            x=observed["Date cible"], y=observed["Prévu"], name=method, mode="lines+markers"
        )
        parts.append(result.predictions.assign(Méthode=method))
    figure.update_layout(
        xaxis_title="Date cible (UTC)" if reference.utc else "Date cible",
        yaxis_title=reference.settings.target,
        height=360,
        hovermode="x unified",
    )
    display_plotly(figure, width="stretch", key=f"forecast_chart_{key}")
    rows = pd.concat(parts, ignore_index=True)[["Méthode", *reference.predictions.columns]]
    with st.expander("Prévisions par origine et par horizon"):
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Ligne origine et Ligne cible indiquent les positions dans la source, à partir de zéro."
        )
    a, b = st.columns(2)
    with a:
        _table(
            metrics,
            f"forecast_metrics_csv_{key}",
            name="metriques-previsions.csv",
            label="Télécharger les métriques (CSV)",
        )
    with b:
        _table(
            rows,
            f"forecast_rows_csv_{key}",
            name="previsions-chronologiques.csv",
            label="Télécharger les prévisions de test (CSV)",
        )


def _future(results: dict[str, pd.DataFrame], key: str) -> None:
    st.markdown("#### Prévisions après la dernière observation")
    rows = pd.concat([r.assign(Méthode=m) for m, r in results.items()], ignore_index=True)
    rows = rows[["Méthode", *next(iter(results.values())).columns]]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Les dates cibles suivent la dernière observation du périmètre choisi. "
        "Les erreurs pourront être évaluées lorsque les mesures seront disponibles."
    )
    _table(
        rows,
        f"forecast_future_csv_{key}",
        name="previsions-futures.csv",
        label="Télécharger les prévisions futures (CSV)",
    )


def _calendar_test(frame: pd.DataFrame, rows: pd.Index, clock: str, key: str):
    try:
        dates, utc = display_timestamps(frame[clock].iloc[rows])
    except PlantEnergyModelerError as exc:
        st.warning(str(exc))
        return None, None
    dates = dates.dropna().unique().sort_values()
    if len(dates) < 2:
        st.info("Deux dates distinctes sont nécessaires pour définir une période de test.")
        return None, None
    default_start = dates[int(len(dates) * 0.8)].floor("min")
    default_end = dates[-1].floor("min").to_pydatetime() + timedelta(minutes=1)
    left, right = st.columns(2)
    start = left.datetime_input(
        "Début du test (inclus)",
        value=default_start.to_pydatetime(),
        format="DD/MM/YYYY",
        step=60,
        key=f"forecast_start_{key}",
    )
    end = right.datetime_input(
        "Fin du test (exclue)",
        value=default_end,
        format="DD/MM/YYYY",
        step=60,
        key=f"forecast_end_{key}",
    )
    zone = " en UTC" if utc else " dans l’horloge de la source"
    st.caption(
        f"Les bornes du test sont exprimées{zone}. L’apprentissage utilise les dates antérieures "
        "au début. Les dates cibles de tous les horizons doivent appartenir à l’intervalle choisi."
    )
    if start is None or end is None or start >= end:
        st.warning("Choisissez un début de test antérieur à sa fin.")
    return start, end


def _run_model(
    frame: pd.DataFrame,
    rows: pd.Index,
    settings: ForecastSettings,
    name: str,
    *,
    evaluate: bool,
    window: tuple[datetime | None, datetime | None],
    cache: str,
    tuning: ChronosTuningSettings | None,
):
    compute = (
        partial(evaluate_forecast, evaluation_start=window[0], evaluation_end=window[1])
        if evaluate
        else forecast_next
    )
    base = _TUNED_BASES.get(name, name)
    info = _base_info(base) if base in {_BASE, _BOLT, _TTM} else None
    if info and (
        not info.min_context <= settings.context_length <= info.max_context
        or max(settings.horizons) > info.max_horizon
    ):
        raise ValueError(info.limits())
    if tuning is None:
        model = _base_model(info, cache, settings.seed) if info else None
        return compute(frame, settings, source_rows=rows, predictor=model), None

    fitted = None

    def train(contexts, futures):
        nonlocal fitted
        if base == _TTM:
            from plant_energy_modeler.granite_forecast import tune_granite as adjust
        else:
            from plant_energy_modeler.chronos_tuning import tune_chronos as adjust

        fitted = adjust(
            contexts,
            futures,
            cache_dir=Path(cache).expanduser() if cache else None,
            **tuning.model_dump(),
        )
        return fitted

    return compute(frame, settings, source_rows=rows, trainer=train), fitted


def render_forecast(
    frame: pd.DataFrame,
    rows: pd.Index,
    clocks: list[str],
    source_signature: str,
    key: str,
    *,
    root: Path | None = None,
) -> None:
    targets = [
        c for c in frame.select_dtypes(include="number") if not pd.api.types.is_bool_dtype(frame[c])
    ]
    if not clocks or not targets:
        st.info("La prévision nécessite une colonne de dates et une cible numérique.")
        return
    st.caption(
        "La prévision utilise les valeurs passées d’une seule variable à fréquence régulière. "
        "Un horizon de trois pas vise la troisième observation après l’origine."
    )
    a, b = st.columns(2)
    target = a.selectbox("Variable à prévoir", targets, key=f"forecast_target_{key}")
    time = b.selectbox("Horodatage des prévisions", clocks, key=f"forecast_clock_{key}")
    methods = st.multiselect(
        "Méthodes de prévision",
        list(_METHODS),
        default=["Persistance"],
        key=f"forecast_methods_{key}",
    )
    a, b, c = st.columns(3)
    context_key = f"forecast_context_{key}"
    horizons_key = f"forecast_horizons_{key}"
    st.session_state.setdefault(context_key, min(48, max(1, len(rows) // 4)))
    initial = [h for h in (1, 6, 24) if h <= max(1, len(rows) // 5)]
    st.session_state.setdefault(horizons_key, ", ".join(map(str, initial)))
    context = a.number_input("Longueur du contexte (pas)", min_value=1, step=1, key=context_key)
    text = b.text_input("Horizons de prévision (pas)", key=horizons_key)
    split = c.selectbox(
        "Définition du test",
        ["Pourcentage final", "Dates de début et de fin"],
        key=f"forecast_split_{key}",
    )
    calendar = split == "Dates de début et de fin"
    test_pct = 20
    window = (None, None)
    if calendar:
        window = _calendar_test(frame, rows, time, f"{key}_{time}_{source_signature}")
    else:
        test_pct = c.number_input(
            "Test chronologique (%)",
            min_value=5,
            max_value=80,
            value=20,
            key=f"forecast_test_{key}",
        )
        st.caption("L’évaluation réserve la période finale au test.")
    st.caption(
        "Chaque origine utilise le passé alors disponible. Une date manquante dans la fenêtre "
        "écarte cette origine."
    )
    with st.expander(
        "Saisonnalité et régressions sur retards",
        expanded=bool({_SEASONAL, _RIDGE, _ELASTIC}.intersection(methods)),
    ):
        season = st.number_input(
            "Période saisonnière (pas)",
            min_value=1,
            value=24,
            key=f"forecast_season_{key}",
            help=(
                "Retard utilisé pour calculer la MASE de toutes les méthodes. La persistance "
                "saisonnière répète le dernier cycle complet du contexte."
            ),
        )
        if _SEASONAL in methods and season > context:
            st.info(f"La persistance saisonnière nécessite un contexte d’au moins {season} pas.")
        ridge = 1.0
        if _RIDGE in methods:
            ridge = st.number_input(
                "Pénalité Ridge (prévision)",
                value=1.0,
                step=0.01,
                format="%.6g",
                key=f"forecast_ridge_{key}",
            )
        elastic, l1 = 0.01, 0.5
        if _ELASTIC in methods:
            a, b = st.columns(2)
            elastic = a.number_input(
                "Pénalité Elastic Net (alpha)",
                value=0.01,
                step=0.001,
                format="%.6g",
                key=f"forecast_elastic_{key}",
            )
            l1 = b.number_input(
                "Part L1 Elastic Net",
                max_value=1.0,
                value=0.5,
                step=0.05,
                format="%.4g",
                key=f"forecast_l1_{key}",
            )
        if _RIDGE in methods or _ELASTIC in methods:
            st.caption(
                "Les régressions ajustent une équation par horizon à partir des valeurs passées "
                "de la cible. Les retards et les cibles sont centrés et réduits sur "
                "l’apprentissage. Le coefficient de pénalisation doit être supérieur à zéro."
            )
    epochs, hidden, seed = 12, 16, 42
    if "Réseau GRU" in methods:
        if find_spec("torch") is None:
            st.info("Pour le GRU sur CPU, activez PyTorch avec `uv sync --extra ui --extra torch`.")
        with st.expander("Paramètres du réseau GRU"):
            a, b = st.columns(2)
            epochs = a.number_input(
                "Époques GRU", min_value=1, value=12, key=f"forecast_epochs_{key}"
            )
            hidden = b.number_input(
                "Unités cachées GRU", min_value=1, value=16, key=f"forecast_hidden_{key}"
            )
    if {"Réseau GRU", _BASE, _TUNED, _TTM, _TTM_TUNED}.intersection(methods):
        seed = st.number_input(
            "Graine aléatoire",
            min_value=0,
            max_value=2**32 - 1,
            value=42,
            key=f"forecast_seed_{key}",
        )
    caches = {
        base: _foundation_controls(key, seed, base, context_key)
        for base in dict.fromkeys(_TUNED_BASES.get(name, name) for name in methods)
        if base in {_BASE, _BOLT, _TTM}
    }
    tuning = {
        adjusted: _tuning_controls(key, seed, base)
        for adjusted, base in _TUNED_BASES.items()
        if adjusted in methods
    }
    try:
        horizons = _horizons(text)
    except ValueError as exc:
        st.info(str(exc))
        return
    if root is not None:
        from forecast_checkpoint_view import archived_forecasts

        archived_forecasts(
            root,
            key,
            frame,
            rows,
            source_signature,
            target,
            time,
            context,
            horizons,
            clocks,
            targets,
        )
    if not methods:
        st.info("Choisissez au moins une méthode de prévision.")
        return
    st.caption(
        "La prévision après la dernière observation utilise toutes les mesures disponibles "
        "dans le périmètre choisi. La fenêtre de test concerne seulement l’évaluation."
    )
    if tuning:
        st.caption(
            "L’évaluation ajuste chaque modèle sur les fenêtres précédant le test et le compare "
            "à ses poids d’origine et à la persistance aux mêmes dates. La prévision future "
            "ajuste un nouveau modèle sur tout l’historique disponible."
        )
    a, b = st.columns(2)
    evaluate = a.button(
        "Ajuster et comparer sur le test" if tuning else "Évaluer les prévisions",
        key=f"forecast_eval_{key}",
        disabled=calendar and (window[0] is None or window[1] is None or window[0] >= window[1]),
    )
    future = b.button(
        "Ajuster et prévoir après la dernière observation"
        if tuning
        else "Prévoir après la dernière observation",
        key=f"forecast_future_{key}",
    )
    run_methods = methods
    if tuning and evaluate:
        bases = [_TUNED_BASES[name] for name in tuning]
        run_methods = list(dict.fromkeys(["Persistance", *bases, *methods]))
    signature = (
        source_signature,
        tuple(methods),
        target,
        time,
        context,
        tuple(horizons),
        season,
        ridge,
        elastic,
        l1,
        hidden,
        epochs,
        seed,
        tuple(caches.items()),
        tuple(tuning.items()),
    )
    signatures = {"test": (*signature, split, test_pct, window), "future": signature}
    if evaluate or future:
        results, errors, summaries = {}, {}, {}
        chronos_archive = None
        for name in run_methods:
            try:
                if (name == _RIDGE and ridge <= 0) or (name == _ELASTIC and elastic <= 0):
                    raise ValueError("La pénalité doit être strictement positive.")
                if name == _ELASTIC and l1 <= 0:
                    raise ValueError(
                        "La part L1 doit être supérieure à zéro et au plus égale à un."
                    )
                config = ForecastSettings(
                    target=target,
                    time_column=time,
                    context_length=context,
                    horizons=horizons,
                    method=_METHODS[name],
                    seasonal_period=season,
                    ridge_alpha=ridge if name == _RIDGE else 1.0,
                    elastic_alpha=elastic if name == _ELASTIC else 0.01,
                    elastic_l1_ratio=l1 if name == _ELASTIC else 0.5,
                    train_fraction=1 - test_pct / 100,
                    hidden_size=hidden,
                    epochs=epochs,
                    seed=seed,
                    **({"tuning_max_windows": tuning[name].max_windows} if name in tuning else {}),
                )
                with st.spinner(f"Calcul des prévisions · {name}"):
                    results[name], fitted = _run_model(
                        frame,
                        rows,
                        config,
                        name,
                        evaluate=evaluate,
                        window=window,
                        cache=caches.get(_TUNED_BASES.get(name, name), ""),
                        tuning=tuning.get(name),
                    )
                if fitted is not None:
                    summaries[name] = fitted.summary
                    if future and name == _TUNED:
                        chronos_archive = (config, fitted)
            except (
                PlantEnergyModelerError,
                ValueError,
                RuntimeError,
                OSError,
                ImportError,
                OverflowError,
                np.linalg.LinAlgError,
            ) as exc:
                errors[name] = str(exc)
        run = "test" if evaluate else "future"
        st.session_state[f"forecast_result_{run}_{key}"] = (
            signatures[run],
            results,
            errors,
            summaries,
            chronos_archive,
        )
    for run in ("test", "future"):
        saved = st.session_state.get(f"forecast_result_{run}_{key}")
        if saved is None or saved[0] != signatures[run]:
            continue
        for name, error in saved[2].items():
            st.warning(f"{name} · {error}")
        if saved[1]:
            if run == "test":
                _evaluation(saved[1], key)
            else:
                _future(saved[1], key)
            for name, summary in saved[3].items():
                result = saved[1][name]
                audit = result.training_audit if run == "test" else result.attrs["training_audit"]
                utc = result.utc if run == "test" else result.attrs["utc"]
                _show_training(
                    audit, summary, _TUNED_BASES[name], evaluation=run == "test", utc=utc
                )
            if run == "future" and root is not None and saved[4] is not None:
                from forecast_checkpoint_view import save_adjustment

                config, model = saved[4]
                save_adjustment(root, key, config, saved[1][_TUNED], model)
