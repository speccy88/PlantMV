"""Open the tutorial at the current deployment path in a reusable browser window."""

from __future__ import annotations

from functools import lru_cache

import streamlit as st
from streamlit.components.v2.types import ComponentRenderer
from streamlit.runtime import Runtime

TUTORIAL_ROUTE = "tutoriel"


@lru_cache(maxsize=1)
def _launcher(_runtime: Runtime) -> ComponentRenderer:
    return st.components.v2.component(
        "plantmv_tutorial_window",
        html=(
            f'<a href="?vue={TUTORIAL_ROUTE}" target="plantmv-formation" '
            'title="Ouvrir le tutoriel dans une fenêtre séparée">'
            'Exercices de formation <span aria-hidden="true">↗</span></a>'
        ),
        css="""
        a { display: inline-flex; align-items: center; gap: .45em; padding: .25rem 0;
            color: var(--st-text-color, CanvasText); font: inherit;
            text-decoration: underline; text-underline-offset: .18em; }
        a:focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }
        """,
        js="""
        export default function ({ parentElement }) {
          const link = parentElement.querySelector("a");
          const url = new URL(window.location.href);
          url.search = new URL(link.href).search;
          url.hash = "";
          link.href = url.href;
          link.target = "plantmv-formation-" + encodeURIComponent(url.pathname);
          function openTutorial(event) {
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            const options = "popup,width=1100,height=820,resizable=yes,scrollbars=yes";
            const popup = window.open("", link.target, options);
            if (!popup) return; // Keep the native link available when pop-ups are restricted.
            event.preventDefault();
            try {
              const current = new URL(popup.location.href);
              const sameTutorial = current.origin === url.origin &&
                current.pathname === url.pathname &&
                current.searchParams.get("vue") === url.searchParams.get("vue");
              if (!sameTutorial) popup.location.replace(url.href);
            } catch {
              popup.location = url.href;
            }
            popup.focus();
          }
          link.addEventListener("click", openTutorial);
          return () => link.removeEventListener("click", openTutorial);
        }
        """,
    )


def render_tutorial_link() -> None:
    _launcher(Runtime.instance())(key="open_tutorial_window")
