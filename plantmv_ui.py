"""Session-local UI language. Keep source values, project metadata and fitting inputs intact."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as native
from plotly.graph_objects import Figure

_LOCALES = Path(__file__).with_name("locales")
_SLOT = re.compile(r"\{(\d+)\}")
_LANG = "_plantmv_language"
_WIDGET = "_plantmv_language_selector"


def language() -> str:
    return native.session_state.get(
        _LANG, "en" if native.query_params.get("lang") == "en" else "fr"
    )


def language_selector() -> None:
    """An explicit URL language also works for bookmarks and separate training windows."""
    current = language()
    if _WIDGET not in native.session_state:
        native.session_state[_WIDGET] = current

    def change() -> None:
        # Streamlit sends formatted options back to the server. Re-submit the previous
        # canonical values before exposing translated labels to the new renderer.
        restored = native.session_state.pop("_plantmv_selection_keys", set())
        for key in restored:
            if key in native.session_state:
                native.session_state[key] = native.session_state[key]
        native.session_state["_plantmv_restored_options"] = restored
        code = native.session_state[_WIDGET]
        native.session_state[_LANG] = code
        native.query_params["lang"] = code

    native.sidebar.radio(
        "Language" if current == "en" else "Langue",
        ["fr", "en"],
        format_func={"fr": "Français", "en": "English"}.__getitem__,
        key=_WIDGET,
        horizontal=True,
        on_change=change,
    )


@lru_cache(maxsize=1)
def catalogue() -> dict[str, str]:
    result = {}
    for path in sorted(_LOCALES.glob("*.json")):
        result.update(json.loads(path.read_text(encoding="utf-8")))
    return result


@lru_cache(maxsize=1)
def _templates() -> dict[str, list[tuple[re.Pattern[str], str]]]:
    patterns: dict[str, list[tuple[re.Pattern[str], str]]] = {}
    for source, target in catalogue().items():
        if not _SLOT.search(source) or source == "{0} sur {1}":
            continue
        parts = _SLOT.split(source)
        literals = parts[::2]
        if sum(map(len, literals)) < 3:
            continue
        # Match only the fixed text of a known message. Do not evaluate user strings.
        pattern = re.escape(literals[0])
        for index, suffix in zip(parts[1::2], literals[1:], strict=True):
            pattern += "(?P<v" + index + ">.*?)" + re.escape(suffix)
        patterns.setdefault(literals[0][:1], []).append((re.compile(pattern, re.S), target))
    for group in patterns.values():
        group.sort(key=lambda pair: len(pair[0].pattern), reverse=True)
    return patterns


def english(text: str) -> str:
    """Look up UI messages. Interpolated values retain their original precision and units."""
    items = catalogue()
    if text in items:
        return items[text]
    if not text or len(text) > 4000:
        return text
    if " sur " in text and re.fullmatch(r"[0-9]+ sur [0-9]+", text):
        return text.replace(" sur ", " of ")
    for group in (text[:1], ""):
        for pattern, value in _templates().get(group, ()):
            match = pattern.fullmatch(text)
            if match:
                return _SLOT.sub(
                    lambda m, match=match: items.get(match["v" + m[1]], match["v" + m[1]]), value
                )
    heading = re.fullmatch(r"([#]{1,6} |\*\*|[0-9.]+ )(.+?)(\*\*)?", text)
    if heading:
        return heading[1] + items.get(heading[2], heading[2]) + (heading[3] or "")
    return text


def translate(text: str) -> str:
    return english(text) if language() == "en" else text


def _figure(source: Figure) -> Figure:
    # A display copy protects plots collected for a diagnostic report and saved view settings.
    fig = Figure(source)
    for trace in fig.data:
        if isinstance(trace.name, str):
            trace.name = english(trace.name)
        if isinstance(getattr(trace, "hovertemplate", None), str):
            trace.hovertemplate = english(trace.hovertemplate)
    for axis in [*fig.select_xaxes(), *fig.select_yaxes()]:
        if axis.ticktext is not None:
            axis.ticktext = [english(x) if isinstance(x, str) else x for x in axis.ticktext]
        if axis.title.text:
            axis.title.text = english(axis.title.text)
    for item in (fig.layout.title, fig.layout.legend.title, *fig.layout.annotations):
        if item.text:
            item.text = english(item.text)
    return fig


def _headers(data: Any, kwargs: dict[str, Any]) -> None:
    """Translate presentation labels through column_config, never rename the data columns."""
    if not isinstance(data, pd.DataFrame):
        return
    labels = dict(kwargs.get("column_config") or {})
    for col in data.columns:
        if not isinstance(col, str):
            continue
        if col not in labels:
            label = english(col)
            if label != col:
                labels[col] = label
        elif isinstance(labels[col], str):
            labels[col] = english(labels[col])
        elif isinstance(labels[col], dict):
            label = labels[col].get("label") or col
            labels[col] = {**labels[col], "label": english(label)}
    if labels:
        kwargs["column_config"] = labels


_OPTIONS = {"radio", "selectbox", "multiselect", "select_slider", "pills", "segmented_control"}
_TEXT = {
    "header",
    "subheader",
    "title",
    "markdown",
    "caption",
    "text",
    "write",
    "info",
    "success",
    "error",
    "warning",
    "toast",
    "button",
    "link_button",
    "checkbox",
    "toggle",
    "text_input",
    "text_area",
    "number_input",
    "date_input",
    "time_input",
    "slider",
    "download_button",
    "form_submit_button",
    "file_uploader",
    "metric",
    "spinner",
    "dialog",
    "color_picker",
    "expander",
    "popover",
    "status",
    "progress",
}
_BLOCKS = {"container", "expander", "popover", "empty", "form", "status"}
_SPECIAL = {"set_page_config", "columns", "tabs", "plotly_chart", "dataframe", "data_editor"}


class _View:
    """Adapt public Streamlit rendering calls without modifying Streamlit or its global methods."""

    def __init__(self, target: Any) -> None:
        self.target = target

    def __enter__(self) -> _View:
        self.target.__enter__()
        return self

    def __exit__(self, *args: Any) -> Any:
        return self.target.__exit__(*args)

    def __getattr__(self, name: str) -> Any:
        native_method = getattr(self.target, name)
        if name == "sidebar":
            return _View(native_method)
        if name not in _OPTIONS | _TEXT | _SPECIAL | _BLOCKS:
            return native_method

        def render(*args: Any, **kwargs: Any) -> Any:
            if name in _OPTIONS and (key := kwargs.get("key")) is not None:
                native.session_state.setdefault("_plantmv_selection_keys", set()).add(key)
                restored = native.session_state.get("_plantmv_restored_options", set())
                if key in restored and key in native.session_state:
                    restored.discard(key)
                    if name in {"multiselect", "pills", "segmented_control"}:
                        kwargs.pop("default", None)
                    if name == "select_slider":
                        kwargs.pop("value", None)
                    if name in {"selectbox", "radio"} and "index" in kwargs:
                        kwargs["index"] = None
            if language() != "en":
                return _wrap(name, native_method(*args, **kwargs))
            if name in _TEXT | _OPTIONS and args and isinstance(args[0], str):
                args = (english(args[0]), *args[1:])
            for key in ("label", "help", "placeholder", "page_title", "caption", "body"):
                if isinstance(kwargs.get(key), str):
                    kwargs[key] = english(kwargs[key])
            if name in _OPTIONS:
                original = kwargs.get("format_func") or str
                kwargs["format_func"] = lambda value: english(str(original(value)))
            elif name == "tabs" and args:
                args = ([english(x) for x in args[0]], *args[1:])
            elif name in {"dataframe", "data_editor"}:
                _headers(args[0] if args else kwargs.get("data"), kwargs)
            elif name == "plotly_chart" and args and isinstance(args[0], Figure):
                args = (_figure(args[0]), *args[1:])
            return _wrap(name, native_method(*args, **kwargs))

        return render


def _wrap(name: str, result: Any) -> Any:
    if name in {"columns", "tabs"}:
        return [_View(item) for item in result]
    if name in _BLOCKS:
        return _View(result)
    return result


st = _View(native)
