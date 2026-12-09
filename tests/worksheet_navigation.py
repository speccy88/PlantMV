"""Open an explicitly chosen worksheet for UI tests of an individual view."""

from pathlib import Path

from plant_energy_modeler.analysis_catalog import get_active_analysis, legacy_analysis
from plant_energy_modeler.analysis_sheets import (
    SHEET_LABELS,
    create_sheet,
    get_active_sheet,
    list_sheets,
    open_sheet,
)


def workspace(app):
    root = Path(app.session_state["active_project_root"])
    return (get_active_analysis(root) or legacy_analysis(root)).workspace_root(root)


def open_view(app, label):
    if label in {"Modélisation prédictive", "Surveillance"}:
        return app.radio(key="workspace_radio").set_value(label).run()
    directory = workspace(app)
    kind = {"Séries temporelles": "grid", "Statistiques des variables": "statistics"}.get(label)
    if kind is None:
        kind = next(key for key, value in SHEET_LABELS.items() if value == label)
    sheet = next((s for s in list_sheets(directory) if s.kind == kind), None)
    if sheet:
        open_sheet(directory, sheet.id)
    else:
        create_sheet(directory, label, kind)
    return app.run()


def sheet_kind(app):
    return get_active_sheet(workspace(app)).kind


def sheet_key(app, identity):
    return get_active_sheet(workspace(app)).presentation_identity(identity)
