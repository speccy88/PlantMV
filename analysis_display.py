"""Display settings and temporary model transfers for a project analysis."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd
import streamlit as st
from pydantic import Field, field_validator

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import PlantEnergyModelerError
from plant_energy_modeler.preprocessing import PreparedObservations
from plant_energy_modeler.timebase import display_timestamps
from plant_energy_modeler.workbench import _atomic_write


def time_columns(frame: pd.DataFrame, preferred: str | None) -> list[str]:
    """Include identifiable dates when the user selects only measured variables."""
    columns = []
    names = (
        [*frame.columns]
        if preferred not in frame
        else list(dict.fromkeys([preferred, *frame.columns]))
    )
    for name in names:
        series = frame[name]
        if pd.api.types.is_numeric_dtype(series):
            continue
        if pd.api.types.is_datetime64_any_dtype(series):
            if series.notna().any():
                columns.append(name)
            continue
        sample = series.dropna().head(20)
        if not sample.empty:
            try:
                dates, _ = display_timestamps(sample)
            except (PlantEnergyModelerError, ValueError):
                continue
            if dates.notna().any() and (name == preferred or dates.notna().mean() >= 0.8):
                columns.append(name)
    return columns


def visible_preparation(
    prepared: PreparedObservations, source_columns: pd.Index, chosen_columns: pd.Index
) -> PreparedObservations:
    """Apply stored operations with all inputs before projecting the analysis variables."""
    derived = prepared.frame.columns.difference(source_columns, sort=False)
    return replace(prepared, frame=prepared.frame.loc[:, [*chosen_columns, *derived]])


class AnalysisDisplay(StrictModel):
    quartile_variables: list[str] | None = None
    quartile_all_points: bool = False
    quartile_by_column: bool = False
    quartile_column: str | None = None
    quartile_groups: dict[str, list[str]] = Field(default_factory=dict)
    correlation_scope: Literal["analysis", "project", "subset"] = "analysis"
    correlation_view: Literal["matrix", "reference"] = "matrix"
    correlation_reference: str | None = None
    correlation_compared: str | None = None
    correlation_absolute: bool = False
    correlation_descending: bool = False
    correlation_variables: list[str] | None = None
    correlation_groups: list[str | None] | None = None
    correlation_pair: tuple[str, str] | None = None
    correlation_regression: bool = False
    correlation_enlarged: bool = False
    correlation_use_period: bool = False
    scatter_x: str | None = None
    scatter_y: str | None = None
    scatter_regression: bool = False
    statistic_columns: list[str] | None = None
    statistics_by_group: bool = False
    statistic_groups: list[str | None] | None = None
    statistics_use_period: bool | None = None
    schema_version: Literal["1.0"] = "1.0"
    mode: str = "ACP"
    stage: str = "Brutes"
    intermediate: int = 1
    intermediate_anchor: str | None = None
    intermediate_label: str | None = None
    stage_notice: str | None = None
    pca_variables: list[str] | None = None
    pca_color_mode: Literal["Par groupe", "Par valeur de variable"] | None = None
    pca_color: str | None = None
    diagnostic_axes: tuple[str, str] | None = None
    component_names: dict[str, dict[str, str]] = Field(default_factory=dict)
    clock: str | None = None
    time_variables: list[str] | None = None
    start: datetime | None = None
    end: datetime | None = None
    mark: str = "Points"
    layout: str = "Grille des variables"
    detail_variable: str | None = None
    grid_sort: str = "Ordre de sélection"
    grid_page: int = Field(default=1, ge=1)
    overlay_color: str = "Par variable"
    overlay_scale: Literal["Axe Y commun", "Un axe Y par variable"] = "Axe Y commun"
    overlay_visible_axes: list[str] | None = None
    overlay_sides: dict[str, Literal["Gauche", "Droite"]] = Field(default_factory=dict)
    histogram_bins: int = Field(default=10, ge=1, le=250)
    histogram_variable: str | None = None
    y_limits: dict[str, float | None] = Field(default_factory=dict)

    @field_validator("layout", mode="before")
    @classmethod
    def migrate_panels(cls, value: object) -> object:
        return "Grille des variables" if value == "Panneaux séparés" else value


class AnalysisDisplayStore:
    def __init__(
        self,
        workspace: Path,
        identity: str,
        *,
        observation_key: str,
        named: bool,
        series_key: str | None = None,
        defaults: AnalysisDisplay | None = None,
    ) -> None:
        self.identity = identity
        self.observation_key = observation_key
        self.series_key = series_key if series_key is not None else observation_key
        self.named = named
        self.file = workspace / "exploration" / f"display-{identity}.json"
        self.settings = defaults if defaults is not None else AnalysisDisplay()
        if self.file.exists():
            self.settings = AnalysisDisplay.model_validate_json(self.file.read_bytes())

    def widget(self, base: str) -> str:
        return f"{base}_{self.identity}" if self.named else base

    def save(self, **changes: object) -> None:
        changes = {
            key: value for key, value in changes.items() if getattr(self.settings, key) != value
        }
        if not changes:
            return
        with analysis_write_lock(self.file.parent):
            latest = (
                AnalysisDisplay.model_validate_json(self.file.read_bytes())
                if self.file.exists()
                else self.settings
            )
            state = AnalysisDisplay.model_validate({**latest.model_dump(), **changes})
            _atomic_write(self.file, state.model_dump_json(indent=2).encode())
            self.settings = state

    def series_settings(self, *, restore: bool) -> None:
        clock_key = f"series_clock_{self.series_key}"
        clock = st.session_state.get(clock_key, self.settings.clock)
        if not clock:
            if restore:
                for field, widget in (("mark", "series_mark"), ("layout", "series_layout")):
                    if widget not in st.session_state:
                        st.session_state[widget] = getattr(self.settings, field)
            return
        stem = hashlib.sha256(f"{self.series_key}/{clock}".encode()).hexdigest()[:12]
        keys = {
            "clock": clock_key,
            "time_variables": f"series_variables_saved_{stem}",
            "start": f"series_start_{stem}",
            "end": f"series_end_{stem}",
            "mark": "series_mark",
            "layout": "series_layout",
            "detail_variable": f"series_detail_saved_{stem}",
            "grid_sort": f"series_grid_sort_saved_{stem}",
            "grid_page": f"series_grid_page_saved_{stem}",
            "overlay_color": f"series_overlay_color_saved_{stem}",
            "overlay_scale": f"series_overlay_scale_saved_{stem}",
            "overlay_visible_axes": f"series_overlay_axes_saved_{stem}",
            "overlay_sides": f"series_overlay_sides_saved_{stem}",
        }
        if restore:
            for field, widget in keys.items():
                value = getattr(self.settings, field)
                if value is not None and widget not in st.session_state:
                    st.session_state[widget] = value
            for key, value in self.settings.y_limits.items():
                if (
                    key.startswith(("y_min_", "y_max_"))
                    and key not in st.session_state
                    and stem in key
                ):
                    st.session_state[key] = value
        else:
            changes = {
                field: st.session_state[widget]
                for field, widget in keys.items()
                if widget in st.session_state
            }
            limits = {
                key: st.session_state[key]
                for key in st.session_state
                if key.startswith(("y_min_", "y_max_")) and stem in key
            }
            self.save(**changes, y_limits={**self.settings.y_limits, **limits})


def enter_analysis(workspace: Path, identity: str, *, observation_key: str | None = None) -> None:
    """Change the presentation context while retaining transfers within an analysis."""
    scope = str(workspace.resolve()), identity
    previous = st.session_state.get("_active_process_display")
    if previous == scope:
        return
    for key in ("series_mark", "series_layout"):
        st.session_state.pop(key, None)
    st.session_state["_active_process_display"] = scope
    model_scope = (scope[0], observation_key or identity)
    previous_models = st.session_state.get("_active_process_model_scope")
    if previous_models != model_scope:
        transfers = (
            "monitor_pending_prediction",
            "monitor_pending_predictions",
            "monitor_pending_pca",
            "monitor_pending_limits",
        )
        store = st.session_state.setdefault("_process_view_handoffs", {})
        if previous_models is not None:
            store[previous_models] = {
                key: st.session_state[key] for key in transfers if key in st.session_state
            }
        for key in transfers:
            st.session_state.pop(key, None)
        for key, value in store.get(model_scope, {}).items():
            st.session_state[key] = value
        st.session_state["_active_process_model_scope"] = model_scope
