# ruff: noqa: RUF001
"""Selection of the preparation prefix used by a worksheet."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd
import streamlit as st

from analysis_display import AnalysisDisplayStore
from plant_energy_modeler.exploration_transforms import (
    CalculatedMeasurement,
    FillMissing,
    TimeShift,
)
from plant_energy_modeler.preprocessing import (
    ExponentialSmooth,
    FixedLimits,
    PreparedObservations,
    PreprocessingStep,
    RollingSmooth,
    SelectionTrim,
    TrimRule,
    prepare_exploration,
)

RAW = "Brutes"
PREPARED = "Préparées"
INTERMEDIATE = "Étape intermédiaire"
LAST_TRIM = "Après le dernier rognage actif"


@dataclass(frozen=True)
class StageOption:
    anchor: str
    label: str
    active: bool
    trim: bool


def _describe(step: PreprocessingStep) -> str:
    if isinstance(step, SelectionTrim):
        scope = f"valeurs de {step.variable}" if step.variable else "lignes entières"
        origin = f"Groupe {step.source_group}" if step.source_group else "Sélection"
        return f"{origin} · {scope} · {step.reason}"
    if isinstance(step, FixedLimits):
        bounds = ", ".join(
            f"{sign} {value:g}"
            for sign, value in (("≥", step.lower), ("≤", step.upper))
            if value is not None
        )
        scope = "valeurs" if step.values_only else "lignes"
        return f"Bornes de {step.variable} ({bounds}) · {scope} · {step.reason}"
    if isinstance(step, CalculatedMeasurement):
        return f"Variable calculée · {step.name} = {step.formula}"
    if isinstance(step, TimeShift):
        return f"Décalage · {step.name} ({step.variable}, {step.minutes:+d} min)"
    if isinstance(step, FillMissing):
        method = "Interpolation linéaire" if step.method == "linear" else "Dernière valeur"
        return f"{method} · {step.variable} (maximum {step.max_gap_minutes:g} min)"
    if isinstance(step, RollingSmooth):
        return f"{step.label} · {step.variable} ({step.window} observations)"
    assert isinstance(step, ExponentialSmooth)
    return f"Lissage EWMA · {step.variable} ({step.window} observations)"


def stage_options(steps: Sequence[PreprocessingStep]) -> list[StageOption]:
    options = []
    trim_number = 0
    occurrences: Counter[str] = Counter()
    for position, step in enumerate(steps, start=1):
        label = f"Étape {position} · "
        if isinstance(step, TrimRule):
            trim_number += 1
            label += f"Rognage {trim_number} · {_describe(step)}"
            if not step.active:
                label += " (désactivé)"
            options.append(StageOption(step.trim_id, label, step.active, True))
        else:
            digest = hashlib.sha256(step.model_dump_json().encode()).hexdigest()
            occurrences[digest] += 1
            anchor = f"{digest}/{occurrences[digest]}"
            options.append(StageOption(anchor, label + _describe(step), True, False))
    return options


def select_stage(
    options: list[StageOption],
    display: AnalysisDisplayStore,
    stage_identity: str,
    *,
    added_step: bool,
) -> tuple[str, int]:
    stage_key = f"exploration_stage_{stage_identity}"
    step_key = f"intermediate_step_{stage_identity}"
    owner = "_preparation_stage_display"
    # Main worksheets in two projects can legitimately use the same source hash.
    if st.session_state.get(owner) != str(display.file):
        st.session_state.pop(stage_key, None)
        st.session_state.pop(step_key, None)
        st.session_state[owner] = str(display.file)
    chosen = st.session_state.get(stage_key) or display.settings.stage
    by_anchor = {option.anchor: pos for pos, option in enumerate(options, start=1)}
    anchor = display.settings.intermediate_anchor
    deleted = bool(anchor and anchor not in by_anchor)
    if added_step:
        chosen = PREPARED
    elif chosen == INTERMEDIATE and deleted:
        missing = display.settings.intermediate_label or "Étape intermédiaire"
        display.save(
            intermediate_anchor=None,
            intermediate_label=None,
            intermediate=1,
            stage_notice=f"L’étape enregistrée « {missing} » a été supprimée. "
            "Cette feuille affiche les données brutes. Vous pouvez choisir une autre étape.",
        )
        chosen = RAW
    stages = [RAW, PREPARED]
    if options:
        stages.append(INTERMEDIATE)
    if any(opt.trim for opt in options) or chosen == LAST_TRIM:
        stages.append(LAST_TRIM)
    if chosen not in stages:
        if chosen == INTERMEDIATE:
            display.save(
                stage_notice="La préparation ne contient plus d’étape. "
                "Cette feuille affiche les données brutes."
            )
        chosen = RAW

    if stage_key in st.session_state and st.session_state[stage_key] != chosen:
        st.session_state.pop(stage_key)
    stage = st.radio(
        "Données à afficher",
        stages,
        horizontal=True,
        index=stages.index(chosen),
        key=stage_key,
        help=(
            "Ce choix détermine les données utilisées pour afficher la feuille et effectuer "
            "ses calculs, y compris l’ACP. **Brutes** reprend les mesures de la source. "
            "**Préparées** rejoue toutes les transformations et les rognages actifs "
            "dans leur ordre enregistré. **Étape intermédiaire** s’arrête après l’étape choisie. "
            "**Après le dernier rognage actif** s’arrête à ce rognage et inclut les "
            "transformations qui le précèdent."
        ),
    )
    if not options:
        st.caption(
            "Aucune étape de prétraitement. Les données préparées correspondent à la source."
        )
    if stage != RAW:
        display.save(stage=stage, stage_notice=None)
    else:
        display.save(stage=stage)
        if display.settings.stage_notice:
            st.info(display.settings.stage_notice)
    if stage == INTERMEDIATE:
        # An unchanged selectbox key can leave its old label visible in the browser.
        # Keep the initial key for existing worksheets. Refresh the widget when the
        # options change but restore its chosen operation by its persisted anchor.
        revision = hashlib.sha256(repr(options).encode()).hexdigest()
        initial = st.session_state.setdefault(f"_initial_labels_{step_key}", revision)
        if revision != initial:
            step_key = f"{step_key}_{revision[:16]}"
        st.session_state["_active_intermediate_widget"] = step_key
        position = by_anchor.get(
            anchor or "", min(max(1, display.settings.intermediate), len(options))
        )

        def remember() -> None:
            selected = st.session_state.get(step_key)
            if (
                st.session_state.get(owner) != str(display.file)
                or st.session_state.get("_active_intermediate_widget") != step_key
                or st.session_state.get(stage_key) != INTERMEDIATE
                or not isinstance(selected, int)
                or not 1 <= selected <= len(options)
            ):
                return
            option = options[selected - 1]
            display.save(
                intermediate=selected,
                intermediate_anchor=option.anchor,
                intermediate_label=option.label,
            )

        # The integer displayed by old projects is a position. Rehydrate from the stable
        # identity before constructing the widget after a deletion or a reordered recipe.
        if step_key in st.session_state and st.session_state[step_key] != position:
            st.session_state.pop(step_key)
        position = st.selectbox(
            "Étape de préparation à analyser",
            list(range(1, len(options) + 1)),
            index=position - 1,
            format_func=lambda n: options[n - 1].label,
            key=step_key,
            on_change=remember,
        )
        option = options[position - 1]
        display.save(
            intermediate=position,
            intermediate_anchor=option.anchor,
            intermediate_label=option.label,
        )
        if not option.active:
            st.info(
                "Ce rognage est désactivé. Cette feuille conserve sa position et applique "
                "uniquement les opérations actives qui le précèdent."
            )
        return stage, position
    if stage == LAST_TRIM:
        last = max(
            (i for i, opt in enumerate(options, start=1) if opt.trim and opt.active), default=0
        )
        if not last:
            st.info("Aucun rognage actif. Cette feuille affiche les données brutes.")
        return stage, last
    return stage, len(options) if stage == PREPARED else 0


def prepared_prefix(
    frame: pd.DataFrame, source_key: str, steps: Sequence[PreprocessingStep], *, full: bool
) -> PreparedObservations:
    if not steps:
        return PreparedObservations(frame, pd.RangeIndex(len(frame)), pd.DataFrame())
    # The audit also records disabled rules and group provenance. A model's identity
    # only tracks the applied recipe, so it uses preparation_signature separately.
    stamp = (source_key, tuple(step.model_dump_json() for step in steps))
    cache = "exploration_prepared" if full else "analysis_intermediate"
    cached = st.session_state.get(cache)
    if cached is None or cached[0] != stamp:
        result = prepare_exploration(frame, steps)
        st.session_state[cache] = (stamp, result)
        return result
    return cached[1]


def explain_stage(
    stage: str,
    options: list[StageOption],
    count: int,
    prepared: PreparedObservations,
    visible_rows: int,
) -> None:
    source_rows = len(prepared.frame)
    if stage == INTERMEDIATE or (stage == LAST_TRIM and count):
        label = options[count - 1].label
    else:
        label = "Données préparées" if stage == PREPARED else "Données brutes"
    st.caption(
        f"{label} · {source_rows:,} lignes source · "
        f"{len(prepared.rows):,} après prétraitement · {visible_rows:,} après filtres d’affichage."
    )
    if options:
        applied = sum(item.active for item in options[:count])
        active_trims = sum(item.active and item.trim for item in options[:count])
        with st.expander("Opérations incluses dans cette feuille"):
            st.caption(
                f"Opérations appliquées ({applied}), dont rognages actifs ({active_trims}) · "
                f"Rognages désactivés ignorés à cette étape ({count - applied}) · "
                f"Opérations ultérieures hors de la vue ({len(options) - count})."
            )
            records = []
            for i, option in enumerate(options):
                status = (
                    "Après l’étape choisie"
                    if i >= count
                    else ("Appliquée" if option.active else "Désactivée")
                )
                row = prepared.audit.iloc[i] if i < count else None
                records.append(
                    {
                        "Étape et opération": option.label,
                        "Utilisation": status,
                        "Lignes retirées": int(row["Observations retirées"])
                        if row is not None
                        else None,
                        "Cellules masquées": int(row["Valeurs masquées"])
                        if row is not None
                        else None,
                    }
                )
            st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
