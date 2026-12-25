"""Sidebar navigation to the visible panels of the active worksheet."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from html import escape
from typing import TYPE_CHECKING

from plantmv_ui import st, translate

if TYPE_CHECKING:
    from plant_energy_modeler.sheet_layout import SheetBlock


def block_anchor(block_id: str) -> str:
    return f"element-feuille-{block_id}"


def render_sheet_outline(rows: Sequence[Sequence[SheetBlock]]) -> None:
    """Link to panel headings in reading order, including both sides of a row."""
    blocks = [block for row in rows for block in row]
    if not blocks:
        return
    totals = Counter(block.title for block in blocks)
    occurrences: Counter[str] = Counter()
    items = []
    for block in blocks:
        title = block.title
        occurrences[title] += 1
        suffix = f" ({occurrences[title]}/{totals[title]})" if totals[title] > 1 else ""
        fragment = escape(block_anchor(block.id), quote=True)
        items.append(
            f'<li><a href="#{fragment}" target="_self">{escape(translate(title))}{suffix}</a></li>'
        )
    label = translate("Dans cette feuille")
    st.sidebar.html(
        f'<nav aria-label="{label}"><strong>{label}</strong>'
        '<ul style="margin:.4rem 0; padding-left:1.35rem">' + "".join(items) + "</ul></nav>"
    )
