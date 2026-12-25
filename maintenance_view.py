# ruff: noqa: RUF001
"""Map process measurements and inspect deviations from a healthy operating reference."""

from __future__ import annotations

from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from analysis_display import time_columns
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.maintenance import (
    ConditionScores,
    GraniteInnovationSettings,
    MaintenanceResult,
    MaintenanceSettings,
    evaluate_maintenance,
)
from plant_energy_modeler.timebase import display_timestamps
from plantmv_ui import st
from plot_view import display_plotly


def _granite_options(
    key: str, context_channels: int, num_targets: int, choices: str, horizon: int
) -> GraniteInnovationSettings:
    from plant_energy_modeler.granite_forecast import GRANITE_REVISION, load_granite_channels

    codes = {
        "Poids d’origine": "original",
        "Décodeur ajusté sur l’apprentissage sain": "tuned",
        "Comparer les deux modèles Granite": "both",
    }
    st.caption(
        f"Les poids IBM TTM R2 (révision {GRANITE_REVISION[:12]}) utilisent 512 observations "
        "consécutives par contexte. L’ajustement entraîne le décodeur sur les fenêtres saines "
        "d’apprentissage. Les mêmes poids produisent les prévisions de calibration et de test."
    )
    if find_spec("tsfm_public") is None:
        st.info("Activez Granite TTM avec `uv sync --extra ui --extra ttm`.")
    cache_text = st.text_input(
        "Dossier du cache Granite de surveillance (facultatif)", key=key + "_granite_cache"
    ).strip()
    cache = str(Path(cache_text).expanduser()) if cache_text else None
    if st.button(
        "Télécharger les poids Granite TTM pour la surveillance",
        key=key + "_granite_fetch",
        disabled=num_targets == 0 or context_channels == 0,
    ):
        try:
            with st.spinner("Téléchargement et vérification des poids IBM…"):
                load_granite_channels(
                    num_channels=context_channels,
                    target_indices=tuple(range(num_targets)),
                    cache_dir=cache,
                    offline=False,
                )
        except (RuntimeError, ValueError, ImportError, OSError) as exc:
            st.error(str(exc))
        else:
            st.success("Les poids Granite TTM sont disponibles dans le cache local.")
    params: dict[str, object] = {"method": codes[choices], "cache_dir": cache, "horizon": horizon}
    if codes[choices] != "original":
        a, b, c, d = st.columns(4)
        params.update(
            epochs=a.number_input(
                "Époques d’ajustement Granite", 1, 10, 2, key=key + "_granite_epochs"
            ),
            max_windows=b.number_input(
                "Fenêtres saines d’ajustement au maximum", 1, 512, 32, key=key + "_granite_windows"
            ),
            learning_rate=c.number_input(
                "Taux d’apprentissage du décodeur",
                1e-6,
                1e-3,
                1e-4,
                format="%.6f",
                key=key + "_granite_lr",
            ),
            seed=d.number_input(
                "Graine de l’ajustement Granite", 0, 2**32 - 1, 42, key=key + "_granite_seed"
            ),
        )
    return GraniteInnovationSettings.model_validate(params)


def _settings(frame: pd.DataFrame, rows: pd.Index, key: str) -> MaintenanceSettings | None:
    scoped = frame.iloc[rows]
    columns = frame.columns.tolist()

    def select(
        label: str, choices: list[str], aliases: list[str], tag: str, *, optional: bool = False
    ) -> str | None:
        options: list[str | None] = [None, *choices] if optional else [*choices]
        initial = next((o for o in options if o in aliases), None)
        if initial is None and len(choices) == 1 and not optional:
            initial = choices[0]
        return st.selectbox(
            label,
            options,
            index=options.index(initial) if initial in options else None,
            key=f"{key}_{tag}",
            format_func=lambda x: "Aucune colonne" if x is None else str(x),
        )

    def value(column: str | None, label: str, aliases: list[str], tag: str) -> str | None:
        if column is None:
            return None
        values = scoped[column].astype("string").dropna().unique().tolist()
        return select(label, values, aliases, tag + "_" + column)

    with st.expander("Colonnes et états du procédé", expanded=True):
        left, right = st.columns(2)
        with left:
            times = time_columns(frame, None)
            clock = select("Horodatage des observations", times, ["timestamp", "Time"], "clock")
            aware, timezone = False, None
            if clock:
                _, aware = display_timestamps(scoped[clock].dropna().head(30))
                if not aware:
                    timezone = st.selectbox(
                        "Fuseau des horodatages sans décalage UTC",
                        ["America/Toronto", "UTC", "Autre fuseau IANA"],
                        index=None,
                        key=key + "_timezone",
                    )
                    if timezone == "Autre fuseau IANA":
                        timezone = st.text_input(
                            "Nom du fuseau IANA", key=key + "_zone_name"
                        ).strip()
            asset = select("Colonne de l’actif", columns, ["asset_id"], "asset", optional=True)
            asset_value = value(asset, "Actif à surveiller", [], "asset_value")
        with right:
            run = select(
                "Identifiant de campagne ou de marche", columns, ["run_id"], "run", optional=True
            )
            if asset is None or run is None:
                assumed = [
                    label
                    for missing, label in (
                        (asset is None, "un seul actif"),
                        (run is None, "une seule campagne"),
                    )
                    if missing
                ]
                single = st.checkbox(
                    "La source sélectionnée représente " + " et ".join(assumed),
                    key=f"{key}_single_{asset is None}_{run is None}",
                )
            else:
                single = True
            phase = select("Colonne des périodes", columns, ["split", "phase"], "phase")
        a, b, c = st.columns(3)
        with a:
            train = value(
                phase, "Valeur de la période d’apprentissage", ["train", "Apprentissage"], "train"
            )
        with b:
            calibration = value(
                phase, "Valeur de la période de calibration", ["calibration", "Calibration"], "cal"
            )
        with c:
            test = value(phase, "Valeur de la période de test", ["test", "Test"], "test")
        status: list[tuple[str, str]] = []
        for col, label, alias, tag in (
            (a, "État sain vérifié", "healthy", "healthy"),
            (b, "Bonne qualité des mesures", "quality_good", "quality"),
            (c, "Marche stable", "steady_running", "steady"),
        ):
            with col:
                indicator = select(label + " · colonne", columns, [alias], tag)
                positive = value(
                    indicator,
                    label + " · valeur",
                    ["1", "1.0", "True", "Oui", "oui"],
                    tag + "_value",
                )
                if indicator is not None and positive is not None:
                    status.append((indicator, positive))
        roles = {clock, asset, run, phase, *(col for col, _ in status)}
        numeric = [v for v in frame.select_dtypes(include="number") if v not in roles]
        suggestions = [v for v in ("vibration_rms_mm_s", "temperature_rise_c") if v in numeric]
        if "temperature_rise_c" not in numeric and "bearing_temp_c" in numeric:
            suggestions.append("bearing_temp_c")
        targets = st.multiselect(
            "Indicateurs de condition (Y)", numeric, default=suggestions, key=key + "_targets"
        )
        candidates = [v for v in numeric if v not in targets]
        defaults = [
            v
            for v in (
                "motor_power_kw",
                "speed_rpm",
                "oil_temp_c",
                "oil_pressure_kpa",
                "ambient_c",
                "flow_m3h",
            )
            if v in candidates
        ]
        predictors = st.multiselect(
            "Covariables de fonctionnement (X)",
            candidates,
            default=defaults,
            key=key + "_predictors",
        )
        st.caption(
            "Sélectionnez les mesures de fonctionnement contemporaines des indicateurs. "
            "PlantMV utilise les observations saines pour l’apprentissage et la calibration. "
            "Les mesures valides de la période de test sont évaluées quel que soit leur état sain."
        )
    with st.expander("Paramètres de référence et de surveillance"):
        a, b, c = st.columns(3)
        cadence = a.number_input(
            "Cadence attendue (minutes)",
            min_value=0.000001,
            value=5.0,
            format="%g",
            key=key + "_cadence",
        )
        alpha = b.number_input(
            "Pénalisation Ridge (α)",
            min_value=0.000001,
            value=10.0,
            format="%g",
            key=key + "_alpha",
        )
        consecutive = c.number_input(
            "Dépassements consécutifs requis", min_value=1, value=3, key=key + "_consecutive"
        )
        direction = a.selectbox(
            "Direction de la déviation", ["Hausse", "Baisse", "Deux sens"], key=key + "_direction"
        )
        quantile = b.number_input(
            "Quantile de calibration (%)",
            min_value=0.01,
            max_value=99.99,
            value=99.5,
            key=key + "_quantile",
        )
        threshold = None
        if c.checkbox("Utiliser un seuil de score manuel", key=key + "_manual"):
            threshold = c.number_input(
                "Seuil de score manuel",
                min_value=0.000001,
                value=3.0,
                format="%g",
                key=key + "_limit",
            )
        lead, granite = None, None
        persistence = st.checkbox(
            "Comparer à une innovation de persistance", value=True, key=key + "_innovation"
        )
        choice = st.selectbox(
            "Innovations Granite TTM",
            [
                "Aucune",
                "Poids d’origine",
                "Décodeur ajusté sur l’apprentissage sain",
                "Comparer les deux modèles Granite",
            ],
            key=key + "_granite",
        )
        if persistence or choice != "Aucune":
            maximum = max(1, len(frame)) if choice == "Aucune" else min(96, max(1, len(frame)))
            lead = st.number_input(
                "Avance des innovations (pas)",
                min_value=1,
                max_value=maximum,
                value=min(6, maximum),
                key=key + "_lead_" + str(maximum),
            )
            if choice != "Aucune":
                granite = _granite_options(
                    key, len(targets) + len(predictors), len(targets), choice, lead
                )
        st.caption(
            "Chaque calibration exige au moins 30 résidus sains et une dispersion mesurable. "
            "Un trou, une mesure inadmissible ou un changement de campagne ou de période "
            "interrompt la séquence."
        )
    if (
        not single
        or clock is None
        or phase is None
        or train is None
        or calibration is None
        or test is None
        or not targets
        or not predictors
        or len(status) != 3
        or (asset and asset_value is None)
        or (clock and not aware and not timezone)
    ):
        st.info("Associez les mesures, les périodes et les états à leurs colonnes avant le calcul.")
        return None
    directions: dict[str, Literal["upper", "lower", "both"]] = {
        "Hausse": "upper",
        "Baisse": "lower",
        "Deux sens": "both",
    }
    return MaintenanceSettings(
        time_column=clock,
        targets=targets,
        predictors=predictors,
        phase_column=phase,
        train_value=train,
        calibration_value=calibration,
        test_value=test,
        healthy_column=status[0][0],
        healthy_value=status[0][1],
        quality_column=status[1][0],
        quality_value=status[1][1],
        steady_column=status[2][0],
        steady_value=status[2][1],
        asset_column=asset,
        asset_value=asset_value,
        run_column=run,
        naive_timezone=timezone,
        cadence_minutes=cadence,
        ridge_alpha=alpha,
        quantile=quantile / 100,
        threshold=threshold,
        consecutive=consecutive,
        direction=directions[direction],
        innovation_steps=lead if persistence else None,
        granite=granite,
    )


def _traces(result: ConditionScores, target: str, key: str) -> None:
    data = result.readings
    chart = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05)
    # Explicit breaks retain gaps and run boundaries even when both adjacent scores are finite.
    breaks = np.flatnonzero(data.Segment.diff().ne(0).to_numpy())[1:]
    x = np.insert(
        data["Horodatage UTC"].to_numpy(dtype=object), breaks, np.array([None], dtype=object)
    )
    for row, field, label, color in (
        (1, f"Mesure · {target}", "Mesure", "#278085"),
        (1, f"Estimation · {target}", "Estimation", "#d07527"),
        (2, f"Résidu · {target}", "Résidu signé", "#5367a1"),
        (3, "Score", "Score combiné", "#8e457d"),
    ):
        values = np.insert(data[field].to_numpy(dtype=float), breaks, np.nan)
        chart.add_trace(
            go.Scattergl(
                x=x, y=values, name=label, mode="lines", connectgaps=False, line={"color": color}
            ),
            row=row,
            col=1,
        )
    flags = data.loc[data["À examiner"]]
    chart.add_trace(
        go.Scattergl(
            x=flags["Horodatage UTC"],
            y=flags.Score,
            name="À examiner",
            mode="markers",
            marker={"color": "#bc3935", "size": 7},
        ),
        row=3,
        col=1,
    )
    chart.add_hline(y=result.threshold, line_dash="dash", line_color="#9b5725", row=3, col=1)
    for row, name in [(1, target), (2, "Mesure − estimation"), (3, "Score")]:
        chart.update_yaxes(title_text=name, row=row, col=1)
    chart.update_xaxes(title_text="Horodatage UTC", row=3, col=1)
    chart.update_layout(height=640, legend={"orientation": "h"}, margin={"t": 15})
    display_plotly(chart, key=key)


def _show(result: MaintenanceResult, settings: MaintenanceSettings, key: str) -> None:
    if result.innovation_issue:
        st.warning("Innovation de persistance indisponible. " + result.innovation_issue)
    methods = {"Référence saine (Ridge)": result.reference}
    if result.innovation is not None:
        methods["Innovation de persistance"] = result.innovation
    methods.update(result.granite_scores)
    for name, issue in result.granite_issues.items():
        st.warning(f"{name} · {issue}")
    if settings.granite and result.granite_scores:
        from plant_energy_modeler.maintenance_granite import PERSISTENCE, compare_condition_errors

        with st.expander("Comparer les erreurs aux mêmes instants du test"):
            table = compare_condition_errors(methods, settings.targets)
            st.caption(
                "MAE et RMSE sont exprimées dans les unités de chaque indicateur. La Ridge "
                "estime la condition au même instant. Une innovation compare la mesure à "
                "une prévision émise plus tôt. La persistance sur les fenêtres Granite utilise "
                "les mêmes origines de calibration et de test que Granite."
            )
            st.dataframe(table, hide_index=True, width="stretch")
            if not table.empty:
                st.download_button(
                    "Télécharger la comparaison des erreurs (CSV)",
                    table.to_csv(index=False).encode("utf-8-sig"),
                    "comparaison_condition.csv",
                    mime="text/csv",
                    key=key + "_granite_comparison",
                )
    method = st.radio(
        "Méthode de surveillance", list(methods), horizontal=True, key=key + "_method"
    )
    scored = methods[method]
    target = st.selectbox("Indicateur à afficher", settings.targets, key=key + "_display")
    a, b, c, d = st.columns(4)
    if settings.granite and method in result.granite_scores:
        if "ajusté" in method:
            a.metric("Fenêtres saines d’ajustement", result.granite_training_windows)
        else:
            a.metric(
                "Contexte de comparaison (pas)"
                if method == PERSISTENCE
                else "Contexte Granite (pas)",
                512,
            )
    else:
        a.metric("Apprentissage sain (Ridge)", result.training_count)
    b.metric("Calibration saine", scored.calibration_count)
    c.metric("Scores de test", int(scored.readings.Score.notna().sum()))
    d.metric("Observations à examiner", int(scored.readings["À examiner"].sum()))
    st.caption(
        f"Seuil du score · {scored.threshold:.4g}. Les marques de revue apparaissent après "
        f"{settings.consecutive} dépassements consécutifs. "
        "Le score est disponible à l’horodatage de la mesure."
    )
    _traces(scored, target, key + "_" + method + "_" + target)
    with st.expander("Calibration, coefficients et observations"):
        st.dataframe(scored.calibration, width="stretch")
        if method == "Référence saine (Ridge)":
            st.markdown("**Coefficients en unités physiques**")
            st.dataframe(result.coefficients, width="stretch")
        st.dataframe(scored.readings, width="stretch")
    tag = {
        "Référence saine (Ridge)": "ridge",
        "Innovation de persistance": "persistance",
        "Innovation Granite · poids d’origine": "granite_origine",
        "Innovation Granite · décodeur ajusté": "granite_ajuste",
        "Persistance sur les fenêtres Granite": "persistance_granite",
    }[method]
    st.download_button(
        "Télécharger les observations et scores (CSV)",
        scored.readings.to_csv().encode("utf-8-sig"),
        f"surveillance_{tag}.csv",
        mime="text/csv",
        key=key + "_scores_" + tag,
    )
    st.download_button(
        "Télécharger la calibration (CSV)",
        scored.calibration.to_csv().encode("utf-8-sig"),
        f"calibration_{tag}.csv",
        mime="text/csv",
        key=key + "_cal_" + tag,
    )


def render_maintenance(
    frame: pd.DataFrame, rows: pd.Index, *, key: str, show_title: bool = True
) -> None:
    if show_title:
        st.subheader("Référence de fonctionnement sain")
    st.write(
        "Estimez les indicateurs attendus à partir des conditions de fonctionnement, puis examinez "
        "les écarts persistants sur une période ultérieure."
    )
    if len(rows) == 0:
        st.info("La sélection ne contient aucune observation.")
        return
    key = "maintenance_" + key
    try:
        settings = _settings(frame, rows, key)
        if settings is None:
            return
        columns = [
            settings.time_column,
            settings.phase_column,
            settings.healthy_column,
            settings.quality_column,
            settings.steady_column,
            *settings.targets,
            *settings.predictors,
        ]
        columns.extend(v for v in (settings.asset_column, settings.run_column) if v)
        signature = sha256(settings.model_dump_json().encode())
        signature.update(
            pd.util.hash_pandas_object(frame[columns], index=False).to_numpy().tobytes()
        )
        signature.update(np.asarray(rows, dtype=np.int64).tobytes())
        token = signature.hexdigest()
        if st.button("Calculer les scores de surveillance", key=key + "_fit"):
            with st.spinner("Calcul de la référence et des seuils de surveillance…"):
                result = evaluate_maintenance(frame, settings, source_rows=rows)
            st.session_state[key + "_result"] = token, result
        saved = st.session_state.get(key + "_result")
        if saved and token == saved[0]:
            _show(saved[1], settings, key)
    except (PlantEnergyModelerError, ValueError, OverflowError, np.linalg.LinAlgError) as exc:
        st.error(str(exc))
