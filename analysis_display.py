"""Display settings and temporary model transfers for a project analysis."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field, field_validator

from plant_energy_modeler.analysis_catalog import analysis_write_lock
from plant_energy_modeler.config import StrictModel
from plant_energy_modeler.errors import ConfigurationError, PlantEnergyModelerError
from plant_energy_modeler.preprocessing import PreparedObservations
from plant_energy_modeler.series_grid import GridChart
from plant_energy_modeler.timebase import display_timestamps
from plant_energy_modeler.workbench import _atomic_write
from plantmv_ui import st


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
    study_pair: tuple[str, str] | None = None
    correlation_controls: list[str] = Field(default_factory=list)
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
    indicator_normalized: bool = False
    pca_components: int = Field(default=2, ge=1)
    pca_variables: list[str] | None = None
    pca_color_mode: Literal["Par groupe", "Par valeur de variable"] | None = None
    pca_color: str | None = None
    diagnostic_axes: tuple[str, str] | None = None
    pca_plane_quality: float = Field(default=0.0, ge=0.0, le=1.0)
    pca_correlation_circle: bool = False
    pca_biplot_scale: Literal[
        "Symétrique", "Distances des observations", "Relations entre les variables"
    ] = "Symétrique"
    pca_biplot_variables: list[str] | None = None
    pca_biplot_arrows: int = Field(default=8, ge=1)
    component_names: dict[str, dict[str, str]] = Field(default_factory=dict)
    clock: str | None = None
    time_variables: list[str] | None = None
    start: datetime | None = None
    end: datetime | None = None
    mark: str = "Points"
    layout: str = "Grille des variables"
    detail_variable: str | None = None
    grid_layout: Literal["Grille des variables", "Vue détaillée"] = "Grille des variables"
    grid_mode: Literal["Automatique", "Personnalisée"] = "Automatique"
    grid_charts: list[GridChart] | None = None
    grid_columns: Literal[1, 2] = 2
    grid_sort: str = "Ordre de sélection"
    grid_page: int = Field(default=1, ge=1)
    overlay_color: str = "Par variable"
    overlay_curve_colors: dict[str, Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$")]] = Field(
        default_factory=dict
    )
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


def panel_display_identity(sheet_identity: str, block_id: str) -> str:
    return hashlib.sha256(f"{sheet_identity}/{block_id}".encode()).hexdigest()


def series_clock_key(series_key: str, clock: str) -> str:
    return hashlib.sha256(f"{series_key}/{clock}".encode()).hexdigest()[:12]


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
            if "grid_charts" in changes and latest.grid_charts != self.settings.grid_charts:
                raise ConfigurationError(
                    "La grille a été modifiée dans une autre session. Rechargez la feuille "
                    "pour reprendre la configuration enregistrée."
                )
            state = AnalysisDisplay.model_validate({**latest.model_dump(), **changes})
            _atomic_write(self.file, state.model_dump_json(indent=2).encode())
            self.settings = state

    def copy_panel_settings(self, original_id: str, new_id: str) -> None:
        """Snapshot the original panel display while leaving both copies independently editable."""
        directory = self.file.parent
        original = panel_display_identity(self.identity, original_id)
        new = panel_display_identity(self.identity, new_id)
        with analysis_write_lock(directory):
            source = directory / f"display-{original}.json"
            exists = source.is_file()
            settings = (
                AnalysisDisplay.model_validate_json(source.read_bytes())
                if exists
                else self.settings.model_copy(deep=True)
            )
            if settings.clock:
                old_stem = series_clock_key(original if exists else self.series_key, settings.clock)
                new_stem = series_clock_key(new, settings.clock)
                settings.y_limits = {
                    key.replace(old_stem, new_stem, 1): value
                    for key, value in settings.y_limits.items()
                }
            _atomic_write(
                directory / f"display-{new}.json", settings.model_dump_json(indent=2).encode()
            )
        source_zoom = directory / "zoom" / original
        if source_zoom.is_dir():
            with analysis_write_lock(source_zoom):
                for viewport in source_zoom.glob("*.json"):
                    if viewport.is_file():
                        _atomic_write(
                            directory / "zoom" / new / viewport.name, viewport.read_bytes()
                        )

    def series_settings(self, *, restore: bool, panel: bool = False) -> None:
        layout_field = "grid_layout" if panel else "layout"
        mark_key = f"series_mark_{self.identity}" if panel else "series_mark"
        layout_key = f"series_layout_{self.identity}" if panel else "series_layout"
        clock_key = f"series_clock_{self.series_key}"
        clock = st.session_state.get(clock_key, self.settings.clock)
        if not clock:
            if restore:
                for field, widget in (("mark", mark_key), (layout_field, layout_key)):
                    if widget not in st.session_state:
                        st.session_state[widget] = getattr(self.settings, field)
            return
        stem = series_clock_key(self.series_key, clock)
        # Panel settings share a clock-specific storage key across copies; widget keys remain local.
        saved_stem = series_clock_key("clock", clock) if panel else stem
        keys = {
            "clock": clock_key,
            "time_variables": f"series_variables_saved_{stem}",
            "start": f"series_start_{stem}",
            "end": f"series_end_{stem}",
            "mark": mark_key,
            layout_field: layout_key,
            "detail_variable": f"series_detail_saved_{stem}",
            "grid_sort": f"series_grid_sort_saved_{stem}",
            "grid_page": f"series_grid_page_saved_{stem}",
            "overlay_color": f"series_overlay_color_saved_{stem}",
            "overlay_curve_colors": f"series_overlay_curve_colors_saved_{stem}",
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
                widget = key.replace(saved_stem, stem, 1)
                if (
                    widget.startswith(("y_min_", "y_max_"))
                    and widget not in st.session_state
                    and stem in widget
                ):
                    st.session_state[widget] = value
        else:
            changes = {
                field: st.session_state[widget]
                for field, widget in keys.items()
                if widget in st.session_state
            }
            limits = {
                key.replace(stem, saved_stem, 1): st.session_state[key]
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
            "monitor_pending_context",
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
