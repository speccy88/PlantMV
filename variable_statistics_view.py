# ruff: noqa: RUF001
"""Interactive, sortable table of process statistics by variable or group."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from analysis_display import AnalysisDisplayStore, series_clock_key, time_columns
from observation_view import ObservationView
from plant_energy_modeler.timeseries import prepare_observed_series
from plant_energy_modeler.variable_statistics import STATISTIC_COLUMNS, variable_statistics
from plantmv_ui import st
from time_range_view import select_period

_COLUMN_HELP = {
    "Compte": "Nombre de mesures finies de cette variable.",
    "Écart-type": "Écart-type d’échantillon (n − 1).",
    "Variance": "Variance d’échantillon (n − 1).",
    "Écart médian absolu": "Médiane des écarts absolus à la médiane.",
    "Mode": "Valeur répétée seule en tête des fréquences. Vide en cas d’égalité.",
    "Asymétrie": "Coefficient de Pearson : 3 × (moyenne − médiane) / écart-type.",
    "Aplatissement": "Excès d’aplatissement de Fisher corrigé, pour au moins quatre mesures.",
    "Minimum statistique": "Seuil de Tukey · premier quartile − 1,5 × écart interquartile.",
    "Maximum statistique": "Seuil de Tukey · troisième quartile + 1,5 × écart interquartile.",
}


@st.fragment
def _show_table(table: pd.DataFrame, display: AnalysisDisplayStore) -> None:
    choices = display.settings.statistic_columns
    with st.popover("Colonnes affichées"):
        selected = [
            col
            for i, col in enumerate(STATISTIC_COLUMNS)
            if st.checkbox(
                col, value=choices is None or col in choices, key=f"stat_col_{display.identity}_{i}"
            )
        ]
    display.save(statistic_columns=selected if len(selected) != len(STATISTIC_COLUMNS) else None)
    fixed = ["Nom", "Groupe"] if "Groupe" in table.columns else ["Nom"]
    st.dataframe(
        table.loc[:, fixed + selected],
        hide_index=True,
        width="stretch",
        key=f"variable_stats_table_{display.identity}",
        column_config={
            "Nom": st.column_config.TextColumn(pinned=True),
            **{
                col: st.column_config.NumberColumn(help=help_text)
                for col, help_text in _COLUMN_HELP.items()
            },
        },
    )


def statistic_rows(
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    period_label: str = "des statistiques",
) -> pd.Index | None:
    """Select visible rows, optionally intersected with this item's time window."""
    rows = view.visible
    settings = display.settings
    clocks = time_columns(frame, settings.clock)
    if clocks:
        previous_period = settings.start is not None and settings.end is not None
        limit = st.checkbox(
            "Limiter à une période",
            value=previous_period
            if settings.statistics_use_period is None
            else settings.statistics_use_period,
            key=f"statistics_period_{display.identity}",
        )
        if limit != previous_period or settings.statistics_use_period is not None:
            display.save(statistics_use_period=limit)
        if limit:
            with st.expander(f"Période {period_label}", expanded=True):
                clock = st.selectbox(
                    f"Horodatage {period_label}",
                    clocks,
                    key=f"statistics_clock_{display.identity}",
                    index=clocks.index(settings.clock) if settings.clock in clocks else 0,
                )
                stem = series_clock_key(display.series_key, clock)
                if clock == settings.clock and previous_period:
                    st.session_state.setdefault(f"series_start_{stem}", settings.start)
                    st.session_state.setdefault(f"series_end_{stem}", settings.end)
                series = prepare_observed_series(frame, clock)
                period = select_period(series, stem, variable=None, view=view)
            if period is None:
                return None
            display.save(clock=clock, start=period[0], end=period[1])
            _, dated_rows = series.between(*period)
            rows = rows.intersection(dated_rows, sort=False)
    return rows


def render_variable_statistics(
    frame: pd.DataFrame,
    view: ObservationView,
    display: AnalysisDisplayStore,
    *,
    by_group: bool | None = None,
) -> None:
    if by_group is None:
        st.subheader("Statistiques des variables")
        by_group = (
            st.radio(
                "Calcul des statistiques",
                ["Toutes les variables", "Par groupe"],
                index=int(display.settings.statistics_by_group),
                key=f"statistics_grouping_{display.identity}",
                horizontal=True,
            )
            == "Par groupe"
        )
    display.save(statistics_by_group=by_group)
    rows = statistic_rows(frame, view, display)
    if rows is None:
        return
    settings = display.settings
    if not len(rows):
        st.info("Aucune observation dans la période avec les filtres actifs.")
        return
    numeric = frame.iloc[rows].select_dtypes(include="number")
    if not len(numeric.columns):
        st.info("L’analyse ne contient aucune variable numérique.")
        return
    if by_group:
        samples = {name: sample for name, sample in view.rows_by_group(rows).items() if len(sample)}
        names = list(samples)
        ungrouped = "Observations sans groupe" if "Sans groupe" in names else "Sans groupe"
        saved_groups = settings.statistic_groups
        chosen: Sequence[str | None] = st.multiselect(
            "Groupes à comparer",
            names,
            default=names if saved_groups is None else [g for g in names if g in saved_groups],
            format_func=lambda name: name if name is not None else ungrouped,
            key=f"statistics_groups_{display.identity}",
        )
        display.save(statistic_groups=None if set(chosen) == set(names) else list(chosen))
        if not chosen:
            st.info("Choisissez au moins un groupe à comparer.")
            return
        tables = []
        for name in chosen:
            part = variable_statistics(numeric.iloc[rows.isin(samples[name])])
            part.insert(1, "Groupe", ungrouped if name is None else name)
            tables.append(part)
        table = pd.concat(tables, ignore_index=True)
    else:
        table = variable_statistics(numeric)
    st.caption("Chaque variable utilise ses mesures finies parmi les observations retenues.")
    _show_table(table, display)
