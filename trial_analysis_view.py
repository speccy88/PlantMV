# ruff: noqa: RUF001
"""French controls for design-aware trials and independently verified fault events."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from pydantic import ValidationError

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.trial_analysis import TrialRecipe, TrialReport, compare_campaigns
from plant_energy_modeler.trial_events import EventRecipe, forecast_events, validate_alarms
from plantmv_ui import st, translate

_MODES = [
    "Comparer des campagnes",
    "Ajuster par grade et charge",
    "Valider des alarmes",
    "Prédire un événement",
]


def _pick(title: str, columns: list[str], default: str, key: str) -> str:
    if not columns:
        raise ConfigurationError("Sélectionnez davantage de colonnes pour les rôles distincts.")
    alternatives = {
        "campagne": "campaign",
        "charge": "load",
        "panne": "event_onset",
        "alarme": "alarm",
    }
    if default not in columns:
        default = alternatives.get(default, default)
    choice = st.selectbox(
        title, columns, index=columns.index(default) if default in columns else 0, key=key
    )
    if choice is None:
        raise ConfigurationError("Terminez la sélection des colonnes.")
    return str(choice)


def _campaigns(
    frame: pd.DataFrame, cols: list[str], numeric: list[str], adjusted: bool, key: str
) -> TrialReport | None:
    st.caption(
        "Définissez l’unité expérimentale avant de tester les écarts. "
        "Les lignes d’une même campagne restent regroupées."
    )
    left, right = st.columns(2)
    with left:
        group = _pick("Condition ou phase", cols, "configuration", key + "_group")
        choices = frame[group].astype("string").dropna().unique().tolist()
        if len(choices) < 2:
            raise ConfigurationError("La colonne de condition exige au moins deux modalités.")
        if len(choices) > 500:
            raise ConfigurationError(
                "Choisissez une condition catégorielle de 500 modalités au plus."
            )
    with right:
        paired = (
            not adjusted
            and st.radio(
                "Plan", ["Indépendant", "Apparié ou répété"], horizontal=True, key=key + "_paired"
            )
            == "Apparié ou répété"
        )
        ident = _pick(
            "Identifiant de paire ou bloc" if paired else "Identifiant de campagne",
            [c for c in cols if c != group],
            "campagne",
            key + "_id",
        )
    selection = st.multiselect(
        "Conditions dans l’ordre du contraste",
        choices,
        default=choices[:2],
        max_selections=2 if adjusted else 12,
        key=key + "_groups",
        help="Placez la référence en premier. La seconde condition est l’essai principal.",
    )
    if len(selection) < 2:
        raise ConfigurationError("Sélectionnez une référence puis la condition d’essai.")
    st.caption(
        f"Contraste principal de la deuxième condition moins la première "
        f"({selection[1]} moins {selection[0]})."
    )
    left, right = st.columns(2)
    with left:
        outcome = _pick(
            "Résultat mesuré ou numérateur",
            [c for c in numeric if c not in (group, ident)],
            "kwh_t",
            key + "_out",
        )
        agg = st.selectbox(
            "Valeur par campagne et condition",
            ["Une ligne", "Moyenne", "Rapport des sommes"],
            index=1 if outcome == "kwh_t" and ("campagne" in cols or "campaign" in cols) else 0,
            key=key + "_agg",
        )
        rest = [c for c in numeric if c not in (group, ident, outcome)]
        denominator = (
            _pick("Dénominateur positif", rest, "tonnes", key + "_den")
            if agg == "Rapport des sommes"
            else None
        )
    with right:
        unit = st.text_input(
            "Unité du résultat",
            value="kWh/t" if outcome == "kwh_t" else "",
            key=key + "_unit_" + outcome,
        )
        ranks = False
        grade = None
        baseline = None
        slopes = False
        if adjusted:
            possible = [c for c in cols if c not in (group, ident, outcome, denominator)]
            grade = _pick("Grade", possible, "grade", key + "_grade")
            load_cols = [c for c in rest if c != grade and c != denominator]
            if load_cols and st.checkbox(
                "Ajuster sur la charge initiale",
                value="charge" in load_cols or "load" in load_cols,
                key=key + "_use_x",
            ):
                baseline = _pick("Charge avant intervention", load_cols, "charge", key + "_x")
                slopes = st.checkbox("Pentes distinctes par condition", key=key + "_slopes")
        else:
            ranks = st.checkbox(
                "Tests de rangs",
                key=key + "_rank",
                help="Wilcoxon ou Mann-Whitney, Friedman ou Kruskal-Wallis.",
            )
    if adjusted:
        st.caption(
            "Utilisez des campagnes indépendantes avec un grade fixe et une charge "
            "mesurée avant l’intervention. Analysez la qualité finale séparément."
        )
    else:
        st.caption(
            "Avec plus de deux conditions, le test global complète les contrastes "
            "deux à deux. Les blocs incomplets sont exclus du plan répété."
        )
    aim = st.text_input("Objectif et seuil pratique (facultatif)", key=key + "_aim")
    if not st.toggle("Afficher les résultats", key=key + "_show"):
        return None
    if not unit.strip():
        raise ConfigurationError("Précisez l’unité du résultat avant de calculer.")
    recipe = TrialRecipe(
        campaign=ident,
        condition=group,
        outcome=outcome,
        unit=unit.strip(),
        levels=tuple(selection),
        design="adjusted" if adjusted else "paired" if paired else "independent",
        aggregation="one" if agg == "Une ligne" else "mean" if agg == "Moyenne" else "ratio",
        denominator=denominator,
        grade=grade,
        baseline=baseline,
        different_slopes=slopes,
        ranks=ranks,
        aim=aim,
    )
    return compare_campaigns(frame, recipe)


def _events(
    frame: pd.DataFrame, cols: list[str], numeric: list[str], predict: bool, key: str
) -> TrialReport | None:
    st.caption(
        "L’événement doit provenir d’une confirmation indépendante. Codez chaque "
        "début par 1, l’absence vérifiée par 0 et l’inconnu par une cellule vide."
    )
    clock_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(frame[c])]
    if not clock_cols:
        raise ConfigurationError("Une colonne de temps en UTC est nécessaire.")
    left, right = st.columns(2)
    with left:
        clock = _pick("Horodatage UTC", clock_cols, "period_start_utc", key + "_clock")
        ident = _pick(
            "Identifiant de campagne", [c for c in cols if c != clock], "campagne", key + "_id"
        )
        event = _pick(
            "Début d’événement confirmé",
            [c for c in cols if c not in (clock, ident)],
            "panne",
            key + "_event",
        )
    with right:
        alarm = None
        predictors: list[str] = []
        cutoff = None
        threshold = 0.5
        if predict:
            options = [c for c in numeric if c not in (ident, event, clock)]
            predictors = st.multiselect(
                "Mesures disponibles à l’instant de prévision",
                options,
                default=["vibration"] if "vibration" in options else [],
                key=key + "_predictors",
            )
            times = pd.to_datetime(frame[clock], utc=True, errors="coerce", format="mixed")
            starts = times.groupby(frame[ident]).min().dropna().sort_values()
            if len(starts) < 2:
                raise ConfigurationError("Il faut des campagnes distinctes pour la validation.")
            first = st.selectbox(
                "Première campagne de validation",
                starts.index.tolist()[1:],
                index=max(0, int(0.75 * len(starts)) - 1),
                key=key + "_cutoff",
            )
            cutoff = starts.loc[first].to_pydatetime()
            st.caption(f"Coupure UTC au {cutoff.isoformat()}")
            threshold = st.number_input(
                "Seuil de probabilité",
                min_value=0.001,
                max_value=0.999,
                value=0.5,
                step=0.01,
                format="%.3f",
                key=key + "_threshold",
            )
        else:
            alarm = _pick(
                "Alarme binaire",
                [c for c in cols if c not in (ident, event, clock)],
                "alarme",
                key + "_alarm",
            )
        minutes = int(st.number_input("Cadence (min)", 1, 1440, 15, key=key + "_minutes"))
        steps = int(st.number_input("Horizon (pas)", 1, 10080, 2, key=key + "_steps"))
    st.caption(
        f"Fenêtre prospective de {minutes * steps} minutes. Les changements de campagne "
        "et les interruptions délimitent les séquences."
    )
    definition = st.text_input(
        "Définition et source des événements",
        placeholder="Ex. rupture confirmée par l’inspection indépendante",
        key=key + "_definition",
    )
    if predict:
        st.caption(
            "Fixez le seuil avant la validation. Tout réglage ultérieur exige une "
            "nouvelle période témoin. Excluez les variables calculées après l’instant visé."
        )
    if not st.toggle("Afficher les résultats", key=key + "_show"):
        return None
    if not definition.strip():
        raise ConfigurationError("Décrivez comment les événements ont été confirmés.")
    recipe = EventRecipe(
        campaign=ident,
        event=event,
        alarm=alarm,
        predictors=tuple(predictors),
        cutoff=cutoff,
        clock=clock,
        threshold=threshold,
        cadence_minutes=minutes,
        horizon_steps=steps,
        definition=definition,
    )
    return forecast_events(frame, recipe) if predict else validate_alarms(frame, recipe)


def _show(report: TrialReport, key: str) -> dict[str, object]:
    if isinstance(report.recipe, TrialRecipe):
        contrast = report.tables.get("Contrastes")
        if contrast is not None:
            val = contrast.iloc[0]["Écart moyen"]
            st.metric("Écart moyen du contraste principal", f"{val:+.4g} {report.recipe.unit}")
        grade = report.tables.get("Contrastes par grade")
        if grade is not None:
            st.caption(f"Effet de l’essai par grade ({report.recipe.unit})")
            metric = translate("Écart estimé")
            st.bar_chart(
                grade.rename(columns={"Écart estimé": metric}), x="Grade", y=metric, height=200
            )
    for title, table in report.tables.items():
        if table.empty:
            continue
        with st.expander(title, expanded=len(table) <= 12):
            display = table.copy(deep=False)
            for column in ("Classe", "Statut", "État", "Test", "Période", "Modèle"):
                if column in display:
                    display[column] = display[column].map(
                        lambda value: (
                            translate("Fréquence initiale des événements")
                            if value == "Taux d’apprentissage"
                            else translate(value)
                            if isinstance(value, str)
                            else value
                        )
                    )
            st.dataframe(display, hide_index=True, width="stretch")
    for note in report.notes:
        st.caption(note)
    payload = report.export()
    st.download_button(
        "Télécharger les réglages et résultats (JSON)",
        data=json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        file_name="essai_plantmv.json",
        mime="application/json",
        key=key + "_export",
    )
    return payload


def render_trials(
    frame: pd.DataFrame, key: str, *, non_quantitative: set[str] | None = None
) -> dict[str, object] | None:
    """Render only the supplied observations. The caller chooses the analysis population."""
    cols = [c for c in frame if isinstance(c, str)]
    if frame.empty or not frame.columns.is_unique or len(cols) < 3:
        st.info("Choisissez au moins trois colonnes distinctes et une plage de données.")
        return None
    numeric = [
        c
        for c in cols
        if c not in (non_quantitative or set()) and pd.api.types.is_numeric_dtype(frame[c])
    ]
    mode = st.selectbox("Analyse des campagnes", _MODES, key=f"{key}_trial_mode")
    prefix = f"{key}_trial_{_MODES.index(mode)}"
    try:
        if mode in _MODES[:2]:
            result = _campaigns(frame, cols, numeric, mode == _MODES[1], prefix)
        else:
            result = _events(frame, cols, numeric, mode == _MODES[3], prefix)
        if result is not None:
            return _show(result, prefix)
    except ConfigurationError as exc:
        st.warning(str(exc))
    except (ValidationError, ValueError, np.linalg.LinAlgError, OverflowError):
        st.warning("Vérifiez le format des colonnes, la cadence et la variation des mesures.")
    return None
