# ruff: noqa: RUF001
"""Statistical studies within the selected PlantMV analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pandas as pd

from analysis_display import AnalysisDisplayStore
from association_view import render_pair_review, snapshot_controls
from observation_view import ObservationView
from plant_energy_modeler.correlations import correlation_measurements
from plant_energy_modeler.study import (
    QUANTITATIVE,
    Dictionary,
    Role,
    Tag,
    cohort_key,
    load_dictionary,
    save_dictionary,
    source_folder,
    tag_audit,
)
from plantmv_ui import st
from trial_analysis_view import render_trials

TASKS = ["Guide", "Dictionnaire", "Corrélation", "Essais et événements", "Archives"]


def _edit(data: pd.DataFrame, folder: Path, book: Dictionary, key: str) -> None:
    st.caption(
        "Les rôles guident les études. Les bornes signalent les dépassements "
        "sans supprimer de ligne."
    )
    name = st.selectbox("Variable à documenter", list(data.columns), key=key + "_tag")
    tag = book.tags.get(name)
    options = list(get_args(Role))
    with st.form(key + "_entry_" + str(name)):
        left, right = st.columns(2)
        role = left.selectbox("Rôle", options, index=options.index(tag.role) if tag else 0)
        unit = right.text_input(
            "Unité", tag.unit if tag else data.attrs.get("plantmv_units", {}).get(name, "")
        )
        origin = left.text_input("Source ou formule", tag.origin if tag else "")
        basis = right.text_input(
            "Base temporelle", tag.basis if tag else "", placeholder="15 minutes, UTC"
        )
        aggregation = left.text_input(
            "Agrégation",
            tag.aggregation if tag else "",
            placeholder="Moyenne pondérée par la durée",
        )
        availability = right.text_input(
            "Disponibilité",
            tag.availability if tag else "",
            placeholder="Connue avant le début de la campagne",
        )
        low = left.number_input("Minimum plausible", value=tag.low if tag else None)
        high = right.number_input("Maximum plausible", value=tag.high if tag else None)
        if st.form_submit_button("Enregistrer la définition", type="primary"):
            if role in QUANTITATIVE and name not in correlation_measurements(data[[name]]):
                st.warning("Cette colonne ne contient aucune mesure numérique exploitable.")
                return
            updated = Tag(
                role=role,
                unit=unit,
                origin=origin,
                basis=basis,
                aggregation=aggregation,
                availability=availability,
                low=low,
                high=high,
            )
            new = Dictionary(tags={**book.tags, name: updated})
            save_dictionary(folder, book, new)
            book = new
            st.success("Définition enregistrée pour cette analyse et sa source.")
    if book.tags:
        st.dataframe(tag_audit(data, book), hide_index=True, width="stretch")
        st.download_button(
            "Exporter le dictionnaire",
            book.model_dump_json(indent=2),
            "dictionnaire.json",
            "application/json",
            key=key + "_tags_json",
        )
    with st.expander("Importer un dictionnaire JSON"):
        file = st.file_uploader("Dictionnaire à fusionner", type="json", key=key + "_import")
        if file is not None:
            incoming = Dictionary.model_validate_json(file.getvalue())
            matched = {k: v for k, v in incoming.tags.items() if k in data}
            st.write("Variables reconnues", list(matched))
            if matched and st.button(
                "Appliquer et remplacer les définitions correspondantes", key=key + "_merge"
            ):
                save_dictionary(folder, book, Dictionary(tags={**book.tags, **matched}))
                st.rerun()


def _guide(key: str) -> None:
    hints = {
        "Expliquer deux mesures": "Ouvrez Corrélation. Fixez deux mesures et les facteurs "
        "de charge communs. Comparez Pearson, Spearman et les résidus sur les mêmes lignes.",
        "Comparer des configurations": "Ouvrez Essais et événements. Fixez le contraste, "
        "la plage commune et le changement minimal utile dans l’unité du procédé.",
        "Évaluer un bilan énergétique": "Dans Analyse énergétique, définissez les périodes. "
        "Vérifiez le compteur, les heures locales, les exclusions et les erreurs ultérieures.",
        "Diagnostiquer des capteurs": "Dans Feuilles → Diagnostics ACP, séparez référence, "
        "calibration et validation. Dépliez Variance représentée par capteur sous le résumé.",
        "Vérifier des alarmes": "Dans Essais et événements, validez les alarmes sur des "
        "défauts confirmés. Fixez la fenêtre et comptez les épisodes par heure couverte.",
        "Prévoir un événement": "Dans Essais et événements, indiquez les dates d’événements, "
        "la cadence et l’horizon. Réservez des campagnes ultérieures et fixez le seuil avant "
        "de les consulter.",
    }
    goal = st.selectbox("Décision à documenter", list(hints), key=key + "_goal")
    unit = st.radio(
        "Unité d’observation",
        ["Lecture successive", "Campagne indépendante", "Paire ou phase répétée"],
        horizontal=True,
        key=key + "_unit",
    )
    st.info(hints[goal])
    destination = {
        "Expliquer deux mesures": "Corrélation",
        "Comparer des configurations": "Essais et événements",
        "Vérifier des alarmes": "Essais et événements",
        "Prévoir un événement": "Essais et événements",
    }.get(goal)
    if destination:

        def open_tool() -> None:
            st.session_state[key + "_mode"] = destination
            if destination == "Essais et événements":
                st.session_state[key + "_trial_mode"] = {
                    "Comparer des configurations": "Comparer des campagnes",
                    "Vérifier des alarmes": "Valider des alarmes",
                    "Prévoir un événement": "Prédire un événement",
                }[goal]

        st.button("Ouvrir " + destination, on_click=open_tool, key=key + "_next")
    if unit == "Lecture successive":
        st.write(
            "Vérifiez les lacunes et la dépendance temporelle. Regroupez les lectures "
            "par campagne avant tout test de groupes."
        )
    elif unit == "Paire ou phase répétée":
        st.write(
            "Conservez un identifiant commun aux conditions. Vérifiez les paires "
            "incomplètes et les changements de grade."
        )
    else:
        st.write(
            "Vérifiez qu’aucune campagne ne représente deux unités indépendantes. "
            "Comparez les effets et leurs intervalles en unités physiques."
        )
    st.caption("Commencez par le dictionnaire pour distinguer mesure, code et intervention.")


def render_study(
    workspace: Path,
    source: str,
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    stage: str,
) -> None:
    folder = source_folder(workspace, source)
    book = load_dictionary(folder)
    data = frame.iloc[view.visible].set_axis(view.visible)
    key = "study_" + display.identity
    st.subheader("Études statistiques")
    st.caption(
        f"{len(data)} lignes visibles sur {len(frame)} · Étape {stage}. "
        "Les filtres actifs sont appliqués."
    )
    mode = st.radio("Outil statistique", TASKS, horizontal=True, key=key + "_mode")
    if mode == "Guide":
        _guide(key)
    elif mode == "Dictionnaire":
        _edit(data, folder, book, key)
    elif mode == "Corrélation":
        numeric = correlation_measurements(data)
        options = [c for c in numeric if c not in book.tags or book.tags[c].role in QUANTITATIVE]
        if len(options) < 2:
            st.info("Il faut deux mesures numériques de rôles compatibles.")
            return
        left, right = st.columns(2)
        old_x, old_y = display.settings.study_pair or (options[0], options[1])
        x = left.selectbox(
            "Mesure X",
            options,
            index=options.index(old_x) if old_x in options else 0,
            key=key + "_x",
        )
        others = [c for c in options if c != x]
        y = right.selectbox(
            "Mesure Y", others, index=others.index(old_y) if old_y in others else 0, key=key + "_y"
        )
        display.save(study_pair=(x, y))
        render_pair_review(numeric, view, display, x, y, key, standalone=True, stage=str(stage))
    elif mode == "Essais et événements":
        excluded = {c for c, tag in book.tags.items() if tag.role not in QUANTITATIVE}
        report = render_trials(data, key, non_quantitative=excluded)
        if report:
            result = {
                "version": 1,
                "méthode": "Essais et événements",
                "n": len(data),
                "étape": str(stage),
                "cohorte": cohort_key(data),
                "résultats": report,
                "dictionnaire": book.model_dump(mode="json"),
            }
            snapshot_controls(folder, key, result)
    else:
        _history(folder, key)


def _history(folder: Path, key: str) -> None:
    files = sorted(folder.glob("resultat-*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    if not files:
        st.info("Archivez une corrélation ou un essai pour le retrouver ici.")
        return
    chosen = st.selectbox(
        "Résultat enregistré", files, format_func=lambda p: p.stem[:20], key=key + "_history"
    )
    payload = chosen.read_bytes()
    saved = json.loads(payload)
    if (
        not isinstance(saved, dict)
        or saved.get("version") != 1
        or not {"méthode", "n"}.issubset(saved)
    ):
        st.warning("Format non pris en charge.")
        return
    st.write(f"{saved['méthode']} · {saved['n']} lignes")
    st.caption(
        "Instantané conservé sans recalcul. La sélection actuelle peut différer "
        "des données d’origine."
    )
    if "interprétation" in saved:
        st.write(saved["interprétation"])
    st.json(saved, expanded=1)
    st.download_button("Exporter cet instantané", payload, chosen.name, "application/json")
