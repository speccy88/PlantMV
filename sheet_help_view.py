"""Illustrated help for the choices in the native sheet creation form."""

import base64
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from streamlit.components.v2.types import ComponentRenderer
from streamlit.runtime import Runtime

from plant_energy_modeler.analysis_sheets import SHEET_LABELS, SheetKind
from plantmv_ui import language, st, translate
from sheet_help_content import SHEET_HELP

_ASSETS = Path(__file__).with_name("ui_assets")
_CARD = """<img class="pm-sheet-image" width="640" height="324" alt="">
<div class="pm-sheet-copy"><strong class="pm-sheet-title"></strong>
<p class="pm-sheet-purpose"></p><p class="pm-sheet-contents"></p>
<small class="pm-sheet-note">Exemple sur données fictives</small></div>"""


@lru_cache(maxsize=1)
def _options() -> list[dict[str, str]]:
    options = []
    for kind, label in SHEET_LABELS.items():
        path = _ASSETS / "sheet_previews" / f"{kind}.png"
        image = base64.b64encode(path.read_bytes()).decode("ascii")
        options.append(
            {"label": label, **asdict(SHEET_HELP[kind]), "image": f"data:image/png;base64,{image}"}
        )
    return options


@lru_cache(maxsize=1)
def _renderer(_runtime: Runtime) -> ComponentRenderer:
    return st.components.v2.component(
        "plantmv_sheet_help",
        html=(
            f'<article class="pm-sheet-card pm-sheet-inline" hidden>{_CARD}</article>'
            f'<article class="pm-sheet-card pm-sheet-tooltip" role="tooltip" '
            f'popover="manual">{_CARD}</article>'
        ),
        css=(_ASSETS / "sheet_help.css").read_text(encoding="utf-8"),
        js=(_ASSETS / "sheet_help.js").read_text(encoding="utf-8"),
        isolate_styles=False,
    )


def render_sheet_help(key: str, selected: SheetKind | None) -> None:
    _renderer(Runtime.instance())(
        key=f"sheet_help_{key}",
        data={
            "widget": f"sheet_kind_{key}",
            "selected": translate(SHEET_LABELS.get(selected, "")) if selected else "",
            "en": language() == "en",
            "options": [
                {k: translate(v) if k != "image" else v for k, v in item.items()}
                for item in _options()
            ],
        },
    )
