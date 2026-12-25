# ruff: noqa: RUF001
"""Import a frozen energy package and inspect calculations for its reference and follow-up."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]

from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.frozen_energy import FrozenEnergyResult, evaluate_frozen_energy
from plant_energy_modeler.frozen_energy_archive import (
    load_energy_archive,
    save_energy_archive,
    saved_energy_archive,
)
from plantmv_ui import st

_FOLLOWUP = "Suivi fourni dans le paquet"
_REFERENCE = "Référence fournie dans le paquet"
_STATUSES = {
    1: "Journée retenue",
    2: "Arrêt ou faible charge",
    3: "Production Q incomplète",
    4: "Données du modèle ou mesure électrique incomplètes",
    5: "Admissibilité de la ligne indéterminée",
}
_LABELS = {
    "date_locale": "Date locale",
    "H": "Durée (h)",
    "statut": "Code qualité",
    "retenu": "Journée retenue",
    "mesure_MWh": "Énergie mesurée (MWh)",
    "observee_MWh": "Énergie observée pour la couverture (MWh)",
    "reference_MWh": "Référence ajustée (MWh)",
    "economie_MWh": "Économies (MWh)",
    "cumul_GWh": "Économies cumulées (GWh)",
    "subvention_CAD": "Équivalent tarifaire estimé (CAD)",
    "jours": "Jours",
    "jours_retenus": "Jours retenus",
    "mois": "Mois",
    "couverture_pct": "Couverture énergétique (%)",
    "incertitude_MWh": "Incertitude (MWh)",
    "FSU_pct": "FSU nominale (%)",
}


def _number(value: float, digits: int = 1) -> str:
    if pd.isna(value) or not np.isfinite(float(value)):
        return "Indisponible"
    return f"{float(value):,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def _energy_chart(daily: pd.DataFrame, *, key: str) -> None:
    accepted = daily["retenu"].fillna(False)
    if not accepted.any():
        st.info("Aucune journée retenue dans la période choisie.")
        return
    figure = go.Figure()
    for column, label, color in (
        ("mesure_MWh", "Énergie mesurée", "#247596"),
        ("reference_MWh", "Référence ajustée", "#bd653b"),
    ):
        figure.add_scatter(
            x=daily["date_locale"],
            y=daily[column].where(accepted),
            name=label,
            mode="lines+markers",
            line={"color": color},
            marker={"size": 4},
            connectgaps=False,
            hovertemplate="%{y:,.2f} MWh<extra>%{fullData.name}</extra>",
        )
    figure.update_layout(
        xaxis_title="Date locale",
        yaxis_title="Énergie quotidienne (MWh)",
        hovermode="x unified",
        height=365,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
        margin={"l": 5, "r": 15, "t": 45, "b": 20},
    )
    st.plotly_chart(figure, width="stretch", key=key)


def _archive_control(comparison: pd.DataFrame | None, result: FrozenEnergyResult) -> None:
    if comparison is None or not {"modele", "perimetre"}.issubset(comparison):
        st.caption("Le paquet ne contient aucun comparatif de suivi pour ce modèle.")
        return
    matched = comparison.loc[
        comparison["modele"].eq(result.model_name)
        & comparison["perimetre"].eq("admissibles_modele")
    ]
    if len(matched) != 1:
        st.caption("Le comparatif du paquet ne contient pas une synthèse unique pour ce modèle.")
        return
    archived = matched.iloc[0]
    records = []
    for core, field in (
        ("jours_retenus", "jours"),
        ("mesure_MWh", "reel_MWh"),
        ("reference_MWh", "predit_MWh"),
        ("economie_MWh", "economies_MWh"),
        ("subvention_CAD", "subvention_CAD"),
        ("couverture_pct", "couverture_energie_pct"),
        ("incertitude_MWh", "incertitude_MWh"),
        ("FSU_pct", "FSU_nominale_pct"),
    ):
        if field not in archived:
            continue
        calculated = result.summary.get(core, float("nan"))
        reference = pd.to_numeric(archived[field], errors="coerce")
        pair = (
            pd.notna(reference)
            and pd.notna(calculated)
            and np.isfinite([reference, calculated]).all()
        )
        difference = float(calculated - reference) if pair else None
        agrees = np.isclose(calculated, reference, rtol=1e-9, atol=1e-6) if pair else None
        records.append(
            {
                "Indicateur": _LABELS[core],
                "Archivé": reference,
                "Recalculé": calculated,
                "Écart": difference,
                "Contrôle": ("Concordant" if agrees else "Écart détecté")
                if pair
                else "Indisponible",
            }
        )
    if not records:
        st.caption("Aucun indicateur commun au calcul et au comparatif archivé.")
        return
    controls = pd.DataFrame(records)
    if controls["Contrôle"].eq("Écart détecté").any():
        st.warning("Un écart dépasse la tolérance de comparaison avec le résultat archivé.")
    st.dataframe(controls, width="stretch", hide_index=True)
    st.caption(
        "Écart = recalculé − archivé. Tolérance absolue de 0,000001 et relative de 0,000000001."
    )


def _coefficient_details(model: dict[str, Any], *, timezone: str) -> None:
    st.caption(
        f"Fuseau des dates locales · {timezone}. "
        "Énergie prévue = durée en heures × puissance moyenne prévue."
    )
    coefficients = model["coefficients"]
    terms = ["Constante", *model["terms"]]
    st.dataframe(
        pd.DataFrame(
            {
                "Terme": terms,
                "Coefficient figé": [coefficients[t] for t in terms],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    stats = model.get("reference_stats", {})
    values = []
    for k, label in (
        ("R2", "R²"),
        ("CV_pct", "CV de référence (%)"),
        ("DW", "Durbin-Watson"),
        ("VIF", "VIF maximal"),
        ("n_effectif", "Nombre effectif de journées"),
        ("couverture_pct", "Couverture énergétique (%)"),
    ):
        if k in stats:
            values.append({"Indicateur de référence": label, "Valeur archivée": stats[k]})
    if values:
        st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch")


def _result_tables(result: FrozenEnergyResult, *, followup: bool, key: str) -> None:
    labels = _LABELS.copy()
    if not followup:
        labels.update(economie_MWh="Écart de référence (MWh)", cumul_GWh="Écart cumulé (GWh)")
    hidden = (
        []
        if followup
        else ["subvention_CAD", "incertitude_MWh", "FSU_pct", "statut", "observee_MWh"]
    )
    daily = result.daily.drop(columns=hidden, errors="ignore")
    with st.expander("Résultats mensuels"):
        st.dataframe(
            result.monthly.drop(columns=hidden, errors="ignore").rename(columns=labels),
            hide_index=True,
            width="stretch",
        )
    st.markdown("#### Résultats quotidiens")
    status = st.selectbox(
        "Journées du tableau",
        ["Toutes les journées", "Journées retenues", "Journées exclues"],
        key=key + "_rows",
    )
    if status != "Toutes les journées":
        daily = daily.loc[daily["retenu"].eq(status == "Journées retenues")]
    export = daily.copy()
    export["date_locale"] = pd.to_datetime(export["date_locale"]).dt.strftime("%Y-%m-%d")
    if not followup:
        export = export.rename(
            columns={"economie_MWh": "ecart_reference_MWh", "cumul_GWh": "ecart_cumule_GWh"}
        )
    st.dataframe(
        daily.rename(columns=labels),
        width="stretch",
        hide_index=True,
        column_config={"Date locale": st.column_config.DateColumn(format="YYYY-MM-DD")},
    )
    st.download_button(
        "Exporter les résultats quotidiens (CSV)",
        export.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{'suivi' if followup else 'reference'}_energie_quotidienne.csv",
        mime="text/csv",
        key=key + "_export",
        on_click="ignore",
    )


def render_frozen_energy(root: Path) -> None:
    st.title("Modèle énergétique figé")
    key = "frozen_energy_" + hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    try:
        path = saved_energy_archive(root)
    except (PlantEnergyModelerError, OSError, ValueError) as exc:
        st.error(f"Lecture du projet impossible. {exc}")
        return
    with st.expander("Importer un paquet de modèle", expanded=path is None):
        uploaded = st.file_uploader("Paquet du modèle (.zip)", type=["zip"], key=key + "_upload")
        if (
            st.button("Importer le paquet", disabled=uploaded is None, key=key + "_import")
            and uploaded is not None
        ):
            try:
                path = save_energy_archive(root, uploaded.name, uploaded.getvalue())
            except (PlantEnergyModelerError, OSError, ValueError) as exc:
                st.error(f"Importation impossible. {exc}")
            else:
                st.success("Le paquet validé est enregistré dans ce projet.")
    if path is None:
        st.info(
            "Importez un paquet ZIP contenant les modèles figés et les données quotidiennes "
            "de référence et de suivi."
        )
        return
    try:
        stamp = path.stat()
        archive_key = (str(path), stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
        cached = st.session_state.get(key + "_archive")
        if cached is None or cached[0] != archive_key:
            cached = (archive_key, load_energy_archive(path))
            st.session_state[key + "_archive"] = cached
        archive = cached[1]
    except (PlantEnergyModelerError, OSError, ValueError) as exc:
        st.error(f"Lecture du paquet enregistré impossible. {exc}")
        return

    key += "_" + hashlib.sha256(repr(archive_key).encode()).hexdigest()[:12]
    names = list(archive.spec["models"])
    left, right = st.columns([3, 2])
    model = left.selectbox(
        "Modèle à appliquer",
        names,
        index=names.index(archive.spec["primary_model"]),
        key=key + "_model",
    )
    period = right.radio("Données à évaluer", [_FOLLOWUP, _REFERENCE], key=key + "_period")
    followup = period == _FOLLOWUP
    frame = archive.followup if followup else archive.reference
    key += "_followup" if followup else "_reference"
    try:
        dates = pd.to_datetime(frame["date_locale"], format="ISO8601", errors="raise").dt.date
        if dates.empty or dates.isna().any():
            raise ValueError("Des journées sont vides ou sans date.")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        st.error(f"Dates locales illisibles dans le paquet enregistré. {exc}")
        return
    start, finish = dates.min(), dates.max()
    left, right, reset = st.columns([2, 2, 1], vertical_alignment="bottom")
    first = left.date_input(
        "Début du suivi" if followup else "Début de la référence",
        value=start,
        min_value=start,
        max_value=finish,
        key=key + "_start",
    )
    last = right.date_input(
        "Fin du suivi" if followup else "Fin de la référence",
        value=finish,
        min_value=start,
        max_value=finish,
        key=key + "_end",
    )

    def restore_dates() -> None:
        st.session_state[key + "_start"] = start
        st.session_state[key + "_end"] = finish

    reset.button(
        "Toute la période",
        key=key + "_restore_dates",
        disabled=first == start and last == finish,
        on_click=restore_dates,
    )
    if first > last:
        st.error("La date de début doit précéder ou égaler la date de fin.")
        return
    selected = frame.loc[dates.between(first, last)]
    if selected.empty:
        st.info("Aucune journée dans cet intervalle.")
        return
    try:
        result = evaluate_frozen_energy(
            selected,
            archive.spec,
            archive.filters,
            model,
            period="followup" if followup else "reference",
        )
    except (PlantEnergyModelerError, ValueError, KeyError) as exc:
        st.error(f"Le modèle ne peut pas être appliqué aux journées choisies. {exc}")
        return
    summary = result.summary
    kpis = st.columns(3)
    kpis[0].metric("Jours retenus", f"{summary['jours_retenus']} / {summary['jours']}")
    kpis[1].metric("Énergie mesurée (MWh)", _number(summary["mesure_MWh"]))
    kpis[2].metric("Référence ajustée (MWh)", _number(summary["reference_MWh"]))
    if followup:
        financial = st.columns(3)
        financial[0].metric("Économies (MWh)", _number(summary["economie_MWh"], 2))
        financial[1].metric(
            "Équivalent tarifaire estimé (CAD)", _number(summary["subvention_CAD"], 2)
        )
        financial[2].metric("FSU nominale (%)", _number(summary["FSU_pct"], 2))
        st.caption(
            "Les économies correspondent à la référence ajustée moins l’énergie mesurée des jours "
            "retenus. La FSU nominale suit la convention de l’archive."
        )
    else:
        st.metric("Écart de référence (MWh)", _number(summary["economie_MWh"], 2))
        st.caption(
            "L’écart de référence est la somme des résidus signés des jours retenus, "
            "calculés comme la référence ajustée moins la mesure."
        )
    _energy_chart(result.daily, key=key + "_energy")
    with st.expander("Qualité des journées"):
        st.write(f"Couverture énergétique · {_number(summary['couverture_pct'], 2)} %")
        if followup:
            rule = archive.filters["R4"]
            st.caption(
                f"Le filtre du paquet retient une production quotidienne Q d’au moins "
                f"{_number(rule['Q_daily_min_t_j_inclusive'], 0)} t/j, ou une pointe horaire "
                f"d’au moins {_number(rule['Q_hourly_min_t_j_inclusive'], 0)} t/j avec "
                f"au moins {_number(rule['minimum_qualifying_hours_each'], 0)} h de "
                "fonctionnement de la ligne alimentée. "
                "Les heures de fonctionnement de la ligne alimentée proviennent "
                "de la préparation horaire du paquet."
            )
            counts = result.daily["statut"].value_counts()
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Code": code, "Statut du suivi": label, "Jours": int(counts.get(code, 0))}
                        for code, label in _STATUSES.items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.write(
                "Journées exclues par le masque de référence · "
                f"{summary['jours'] - summary['jours_retenus']}"
            )
    with st.expander("Coefficients figés et qualité de référence"):
        _coefficient_details(archive.spec["models"][model], timezone=archive.spec["timezone"])
    if followup:
        with st.expander("Contrôle avec les résultats archivés"):
            if first == start and last == finish:
                _archive_control(archive.comparison, result)
            else:
                st.caption(
                    "Sélectionnez toute la période de suivi pour comparer les totaux "
                    "au bilan du paquet."
                )
    _result_tables(result, followup=followup, key=key)
