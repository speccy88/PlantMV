# ruff: noqa: RUF001
"""Mouse, keyboard and calendar controls for a shared inclusive time window."""

from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
from streamlit.components.v2.types import ComponentRenderer
from streamlit.runtime import Runtime

from observation_view import ObservationView
from plant_energy_modeler.time_range import brush_window, overview_bins
from plant_energy_modeler.timeseries import ObservedSeries
from plantmv_ui import language, st, translate

_ASSETS = Path(__file__).with_name("ui_assets")


@lru_cache(maxsize=1)
def _period_renderer(_runtime: Runtime) -> ComponentRenderer:
    """Register once per running application, including isolated Streamlit test runtimes."""
    return st.components.v2.component(
        "plantmv_period_overview",
        html="""
            <section class="period-overview" aria-label="Sélection graphique de la période">
              <div class="period-head"><span class="period-variable"></span>
                <span><output aria-label="Période choisie"></output>
                  <span class="period-zone"></span></span>
              </div>
              <div class="period-track" aria-label="Aperçu de toute la chronologie">
                <canvas aria-hidden="true"></canvas>
                <div class="period-band" aria-hidden="true"></div>
                <button type="button" role="slider" aria-label="Début de la période"
                        class="period-handle start"></button>
                <button type="button" role="slider" aria-label="Fin de la période"
                        class="period-handle end"></button>
              </div>
              <div class="period-limits"><span></span><span></span></div>
            </section>
        """,
        css=(_ASSETS / "time_range.css").read_text(encoding="utf-8"),
        js=(_ASSETS / "time_range.js").read_text(encoding="utf-8"),
    )


_EPOCH = datetime(1970, 1, 1)


def select_period(
    series: ObservedSeries, key: str, *, variable: str | None, view: ObservationView | None
) -> tuple[datetime, datetime] | None:
    times = series.data.index
    first = times.min().floor("us").to_pydatetime()
    last = times.max().ceil("us").to_pydatetime()
    fixed = times.min() == times.max()
    duration = last - first
    keys = (f"series_start_{key}", f"series_end_{key}")
    calendar = (f"period_calendar_start_{key}", f"period_calendar_end_{key}")
    widget = f"period_overview_{key}"
    scope = f"{key}/{first.isoformat()}/{last.isoformat()}/{int(series.utc)}"

    def reset() -> None:
        st.session_state[keys[0]], st.session_state[keys[1]] = first, last

    def from_graph() -> None:
        incoming = st.session_state[widget].get("period")
        bounds = brush_window(incoming, scope, first, last)
        if bounds is not None:
            st.session_state[keys[0]], st.session_state[keys[1]] = bounds

    def from_calendar(i: int) -> None:
        new = st.session_state[calendar[i]]
        # A calendar may briefly clear its text during editing or remounting.
        if new is not None:
            st.session_state[keys[i]] = max(first, min(new, last))

    for name, fallback in zip(keys, (first, last), strict=True):
        value = st.session_state.get(name, fallback)
        st.session_state[name] = max(first, min(value, last)) if value is not None else fallback
    start, end = (st.session_state[name] for name in keys)
    title, action = st.columns([4, 1.2], vertical_alignment="center")
    title.markdown("#### Période affichée")
    action.button("Toute la période", key=f"series_reset_{key}", on_click=reset, width="stretch")
    if fixed:
        st.caption("Toutes les observations ont le même horodatage.")
    else:
        st.caption(
            "Glissez sur l’aperçu pour choisir une période, puis déplacez ses bornes. "
            "Au clavier, utilisez Tab puis les flèches."
        )
    if variable not in series.numeric_columns:
        variable = next(iter(series.numeric_columns), None)
    plotted = series.data[variable] if variable is not None else pd.Series(dtype=float)
    if view is not None and variable is not None:
        plotted = plotted.where(series.rows.isin(view.visible))
    low = (start - first) / duration if duration else 0
    high = (end - first) / duration if duration else 1
    render_overview = _period_renderer(Runtime.instance())
    render_overview(
        key=widget,
        data={
            "scope": scope,
            "name": variable or translate("Chronologie"),
            "en": language() == "en",
            "utc": series.utc,
            "firstMs": (first - _EPOCH) / timedelta(milliseconds=1),
            "spanMs": duration / timedelta(milliseconds=1),
            "fixed": bool(fixed),
            "precise": bool(
                first.microsecond or last.microsecond or duration < timedelta(seconds=1)
            ),
            "start": min(low, high),
            "end": max(low, high),
            "bins": overview_bins(plotted, first, last),
        },
        on_period_change=from_graph,
    )
    with st.expander("Saisir les dates et heures"):
        if series.utc:
            st.caption("Les dates et heures sont affichées en UTC.")
        columns = st.columns(2)
        calendar_min = first.replace(second=0, microsecond=0)
        calendar_max = pd.Timestamp(last).ceil("min").to_pydatetime()
        for i, (label, exact) in enumerate(zip(("Début", "Fin"), (start, end), strict=True)):
            minute = exact.replace(second=0, microsecond=0)
            if calendar[i] not in st.session_state or st.session_state[calendar[i]] != minute:
                st.session_state[calendar[i]] = minute
            columns[i].datetime_input(
                label,
                value=None,
                min_value=calendar_min,
                max_value=calendar_max,
                format="DD/MM/YYYY",
                step=60,
                key=calendar[i],
                disabled=bool(fixed),
                on_change=from_calendar,
                args=(i,),
            )
    if start > end:
        st.error("La date de fin doit suivre la date de début ou lui être égale.")
        return None
    return start, end
