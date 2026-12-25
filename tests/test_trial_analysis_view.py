"""Run each French workflow on a generated trial through the actual Streamlit controls."""

import pytest


def _demo() -> None:
    from examples.essais_procede import example_frame
    from trial_analysis_view import render_trials

    render_trials(example_frame(), "t")


def test_trial_view_modes() -> None:
    app = pytest.importorskip("streamlit.testing.v1").AppTest.from_function(
        _demo, default_timeout=30
    )
    app.run()
    for i in range(4):
        app.selectbox(key="t_trial_mode").select_index(i).run()
        if i >= 2:
            app.text_input(key=f"t_trial_{i}_definition").set_value("Événement simulé")
        app.toggle(key=f"t_trial_{i}_show").set_value(True).run()
        assert not app.warning and not app.exception
        assert len(app.dataframe) >= 3
