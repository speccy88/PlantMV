"""Editable name suggestions for new PlantMV objects."""

from collections.abc import Iterable
from itertools import count
from unicodedata import normalize

from plantmv_ui import st, translate


def available_name(
    base: str, names: Iterable[str], *, numbered: bool = False, max_chars: int = 150
) -> str:
    used = {normalize("NFC", name).casefold() for name in names}
    base = normalize("NFC", translate(base))[:max_chars].rstrip()
    if not numbered and base.casefold() not in used:
        return base
    for number in count(1 if numbered else 2):
        suffix = f" {number}" if numbered else f" ({number})"
        candidate = base[: max_chars - len(suffix)].rstrip() + suffix
        if candidate.casefold() not in used:
            return candidate
    raise AssertionError("Un nom reste disponible.")


def refresh_name(key: str, suggested: str) -> None:
    """Refresh the suggestion before rendering the field, retaining a personal name."""
    hint = f"{key}_suggested"
    if key not in st.session_state or st.session_state[key] == st.session_state.get(hint):
        st.session_state[key] = suggested
    st.session_state[hint] = suggested
