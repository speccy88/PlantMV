# ruff: noqa: RUF001
from __future__ import annotations

import hashlib
import json
from datetime import datetime, time
from io import BytesIO
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest
from worksheet_navigation import open_view, sheet_kind

from plant_energy_modeler.config import (
    CsvOptions,
    Frequency,
    ProcessAggregation,
    QualityPolicy,
    TargetConfig,
    TimeConfig,
)
from plant_energy_modeler.dataset_library import data_directory
from plant_energy_modeler.workbench import (
    build_preparation_recipe,
    discover_project,
    load_observation_groups,
    observation_source_key,
    run_features_and_filters,
    run_sanitized_walkthrough,
    save_project_recipe,
    save_source_snapshot,
)


def _app() -> Path:
    return Path(__file__).parents[1] / "app.py"


def _column_key(prefix: str, column: str) -> str:
    digest = hashlib.sha256(column.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _nondefault_project(
    root: Path,
    name: str = "projet-non-defaut",
    *,
    duplicate_policy: str = "keep_last",
    duplicate_aggregation: str | None = None,
) -> Path:
    source = save_source_snapshot(
        root,
        f"{name}.csv",
        (
            b"horodatage;energie;procede_b;procede_a\n"
            b"2026-01-01T01:00:00Z;4,0;10,0;2,0\n"
            b"2026-01-01T02:00:00Z;5,0;12,0;3,0\n"
            b"2026-01-01T03:00:00Z;6,0;14,0;4,0\n"
        ),
    )
    recipe = build_preparation_recipe(
        project_name=name,
        description="Configuration non standard sauvegardée",
        source_path=source,
        sheet=None,
        csv_options=CsvOptions(delimiter=";", decimal=",", encoding="utf-8"),
        timestamp_column="horodatage",
        target_column="energie",
        process_aggregations=[
            ProcessAggregation(column="procede_b", operation="max", unit_label="t/h"),
            ProcessAggregation(column="procede_a", operation="sum", unit_label="kg"),
        ],
        time=TimeConfig(
            source_timezone="America/Vancouver",
            plant_timezone="America/Vancouver",
            plant_day_start=time(6, 30),
            ambiguous_time_policy="second",
            nonexistent_time_policy="shift_backward",
        ),
        target=TargetConfig(
            quantity_kind="interval_energy",
            timestamp_role="interval_end",
            source_unit="kWh",
            nominal_interval_minutes=30,
            last_interval_policy="exclude",
        ),
        frequency=Frequency.HOURLY,
        completeness_threshold=0.8,
        quality=QualityPolicy(
            duplicate_policy=duplicate_policy,
            duplicate_aggregation=duplicate_aggregation,
            negative_energy_policy="error",
            maximum_gap_minutes=45,
            drop_incomplete_periods=True,
        ),
    )
    save_project_recipe(root, recipe)
    return source


def _xlsx_project(root: Path) -> None:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame({"ignorer": [1]}).to_excel(writer, sheet_name="Premiere", index=False)
        pd.DataFrame(
            {
                "horodatage": ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
                "puissance": [4.0, 5.0],
                "production": [10.0, 12.0],
            }
        ).to_excel(writer, sheet_name="Deuxieme", index=False)
    source = save_source_snapshot(root, "source.xlsx", output.getvalue())
    recipe = build_preparation_recipe(
        project_name="projet-xlsx",
        description=None,
        source_path=source,
        sheet="Deuxieme",
        csv_options=None,
        timestamp_column="horodatage",
        target_column="puissance",
        process_aggregations=[
            ProcessAggregation(column="production", operation="mean", unit_label="t/h")
        ],
        time=TimeConfig(source_timezone="UTC", plant_timezone="America/Toronto"),
        target=TargetConfig(
            quantity_kind="interval_average_power",
            timestamp_role="interval_start",
            source_unit="MW",
            nominal_interval_minutes=60,
            last_interval_policy="use_nominal_if_configured",
        ),
        frequency=Frequency.HOURLY,
        completeness_threshold=0.95,
        quality=QualityPolicy(maximum_gap_minutes=120),
    )
    save_project_recipe(root, recipe)


def test_app_accepts_uploaded_csv_and_preserves_inputs(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "upload-project"
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=30).run()

    app.file_uploader(key="source_upload").upload(
        "small.csv",
        (b"timestamp,target,process\n2026-01-01T00:00:00Z,4,1\n2026-01-01T01:00:00Z,5,2\n"),
        "text/csv",
    ).run()
    app.button(key="save_source_button").click().run()
    app.selectbox(key="preparation_source").set_value(str(data_directory() / "small.csv")).run()

    assert len(app.exception) == 0
    assert Path(app.session_state["active_project_root"]) == project
    assert app.radio(key="workspace_radio").value == "Analyse énergétique"
    assert app.selectbox(key="timestamp_column").value in {"timestamp", "target", "process"}
    assert len(app.dataframe) >= 1
    assert not list((project / "source").glob("*.csv"))
    assert (data_directory() / "small.csv").is_file()


def test_pca_imports_xlsx_without_energy_configuration(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "workbook-pca"
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(
            {
                "Nom": ["FIC_vapeur", "FIC_air2", "PIC_air1"],
                "Name": ["FIC_steam", "FIC_air2", "PIC_air1"],
                "Units": ["t/h", "m3/min", "kPa"],
            }
        ).to_excel(writer, sheet_name="Variables", index=False)
        pd.DataFrame(
            {
                "FIC_vapeur": [1.0, 2.0, 3.0, 5.0, None],
                "FIC_air2": [4, 2, 3, 1, 7],
                "PIC_air1": [1, 5, 2, 3, 7],
                "Efficacité": [10, 15, None, 30, 26],
            }
        ).to_excel(writer, sheet_name="Data", index=False)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    app.file_uploader(key="source_upload").upload(
        "chaudiere.xlsx",
        output.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    app.button(key="save_source_button").click().run()
    app.selectbox(key="pca_source").set_value(str(data_directory() / "chaudiere.xlsx")).run()
    assert not app.get("plotly_chart")
    open_view(app, "ACP")

    assert len(app.exception) == 0
    assert len(app.error) == 0
    assert app.selectbox(key="pca_sheet").value == "Data"
    assert {item.value for item in app.subheader} >= {
        "Projection des observations (scores)",
        "Projection des variables (loadings)",
    }
    assert len(app.get("plotly_chart")) == 2
    assert not (project / "project.json").exists()
    next(w for w in app.multiselect if w.label == "Variables de l’ACP").set_value(
        ["FIC_vapeur", "FIC_air2", "PIC_air1"]
    ).run()
    next(w for w in app.radio if w.key.startswith("pca_color_mode")).set_value(
        "Par valeur de variable"
    ).run()
    next(w for w in app.selectbox if w.key.startswith("pca_color_")).set_value("Efficacité").run()
    assert len(app.exception) == 0
    assert {item.label: item.value for item in app.metric}["Observations analysées"] == "4"

    reopened = AppTest.from_file(str(_app()), default_timeout=30).run()
    reopened.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert len(reopened.exception) == 0
    assert reopened.selectbox(key="pca_sheet").value == "Data"
    _, loading_chart = reopened.get("plotly_chart")
    assert "pca_loadings" in loading_chart.proto.id
    figure = json.loads(loading_chart.proto.spec)
    [trace] = figure["data"]
    from plant_energy_modeler.multivariate import project_pca

    model = project_pca(
        pd.read_excel(BytesIO(output.getvalue()), sheet_name="Data"),
        ["FIC_vapeur", "FIC_air2", "PIC_air1"],
    )
    pd.testing.assert_frame_equal(
        pd.DataFrame({"CP1": trace["x"], "CP2": trace["y"]}, index=trace["text"]), model.loadings
    )
    assert figure["layout"]["xaxis"]["range"] == figure["layout"]["yaxis"]["range"]
    assert trace["mode"] == "markers+text"
    assert len(figure["layout"]["shapes"]) == 2

    def bound(session, label):
        return next(item for item in session.number_input if item.label == label)

    def layouts(session):
        scores, loadings = session.get("plotly_chart")
        return tuple(json.loads(chart.proto.spec)["layout"] for chart in (scores, loadings))

    scores_before, loadings_before = layouts(reopened)
    assert "scaleanchor" not in loadings_before["yaxis"]
    bound(reopened, "CP1 minimum").set_value(0.315).run()
    _, partial = layouts(reopened)
    assert partial["xaxis"]["autorange"]
    assert partial["xaxis"]["autorangeoptions"] == {"minallowed": 0.315}
    assert partial["yaxis"] == loadings_before["yaxis"]
    bound(reopened, "CP1 maximum").set_value(0.342).run()
    bound(reopened, "CP2 minimum").set_value(-0.41).run()
    bound(reopened, "CP2 maximum").set_value(0.92).run()
    scores_after, zoomed = layouts(reopened)
    assert scores_after == scores_before
    assert zoomed["xaxis"]["range"] == [0.315, 0.342]
    assert zoomed["yaxis"]["range"] == [-0.41, 0.92]

    bound(reopened, "CP1 minimum").set_value(0.4).run()
    assert any("Le minimum CP1" in error.value for error in reopened.error)
    assert layouts(reopened)[1]["xaxis"] == zoomed["xaxis"]
    restored = AppTest.from_file(str(_app()), default_timeout=30).run()
    restored.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    assert bound(restored, "CP1 minimum").value == 0.315
    assert layouts(restored)[1] == zoomed
    next(b for b in restored.button if b.label == "Réinitialiser CP1").click().run()
    _, reset = layouts(restored)
    assert bound(restored, "CP1 minimum").value is None
    assert bound(restored, "CP1 maximum").value is None
    assert reset["xaxis"] == loadings_before["xaxis"]
    assert reset["yaxis"] == zoomed["yaxis"]
    assert not restored.error and not restored.exception


def test_time_windows_axis_limits_and_groups_are_shared_with_scores(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "serie-xlsx"
    frame = pd.DataFrame(
        {
            "vapeur": [1, 4, 2, 6],
            "Time": pd.date_range("2015-06-01", periods=4),
            "air": [20, 10, 15, 16],
        }
    )
    output = BytesIO()
    frame.to_excel(output, sheet_name="Data", index=False)
    source = save_source_snapshot(project, "mesures.xlsx", output.getvalue())
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Séries temporelles")
    assert len(app.exception) == 0
    assert len(app.error) == 0
    time_input = next(
        item for item in app.selectbox if (item.key or "").startswith("series_clock_")
    )
    assert time_input.value == "Time"
    chooser = next(
        item for item in app.multiselect if (item.key or "").startswith("series_variables_")
    )
    chooser.set_value(["vapeur", "air"]).run()
    assert len(app.get("plotly_chart")) == 2

    next(item for item in app.datetime_input if item.label == "Début").set_value(
        datetime(2015, 6, 2)
    )
    next(item for item in app.datetime_input if item.label == "Fin").set_value(datetime(2015, 6, 3))
    app.run()
    minima = [item for item in app.number_input if item.label == "Y minimum"]
    maxima = [item for item in app.number_input if item.label == "Y maximum"]
    minima[0].set_value(1)
    maxima[0].set_value(8)
    minima[1].set_value(10)
    maxima[1].set_value(21)
    app.run()
    first, second = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert first["layout"]["xaxis"]["range"] == second["layout"]["xaxis"]["range"]
    assert first["layout"]["xaxis"]["range"][0].startswith("2015-06-02")
    assert first["layout"]["yaxis"]["range"] == [1, 8]
    assert second["layout"]["yaxis"]["range"] == [10, 21]

    key = observation_source_key(source, "Data", None)
    app.session_state[f"observation_selection_{key}"] = (1, 2)
    app.run()
    next(item for item in app.text_input if item.label == "Nom du nouveau groupe").set_value(
        "Régime B"
    )
    next(item for item in app.color_picker if item.label == "Couleur").set_value("#1f9861")
    next(item for item in app.selectbox if item.label == "Symbole").set_value("diamond")
    next(item for item in app.slider if item.label == "Taille du marqueur").set_value(12)
    next(item for item in app.button if item.label == "Enregistrer le groupe").click().run()
    assert len(app.exception) == 0
    assert len(app.error) == 0
    open_view(app, "ACP")
    scores = json.loads(app.get("plotly_chart")[0].proto.spec)
    group = next(trace for trace in scores["data"] if trace.get("name") == "Régime B")
    assert group["marker"]["color"] == "#1f9861"
    assert group["marker"]["symbol"] == "diamond"
    assert group["marker"]["size"] == 12


def test_time_series_keeps_the_selecting_chart_and_can_group_its_points(
    tmp_path: Path, monkeypatch
) -> None:
    source = save_source_snapshot(
        tmp_path,
        "mesures.csv",
        b"Time,debit,oxygene\n2015-06-01,21,6\n2015-06-02,28,8\n2015-06-03,19,10\n",
    )
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(tmp_path))
    app = AppTest.from_file(str(_app()), default_timeout=30).run()
    app.radio(key="workspace_radio").set_value("Analyse multivariée").run()
    open_view(app, "Séries temporelles")
    variables = next(w for w in app.multiselect if w.label == "Variables à tracer")
    variables.set_value(["debit", "oxygene"]).run()
    first, second = app.get("plotly_chart")
    originating_id = first.proto.id

    def select_points(points: list[dict[str, object]], geometry: str) -> None:
        # AppTest exposes the chart proto, so send the same widget value as Plotly's frontend.
        states = app._tree.get_widget_states()
        states.widgets.add(
            id=originating_id,
            string_value=json.dumps(
                {"selection": {"points": points, geometry: [{"x": [], "y": []}]}}
            ),
        )
        app._run(states)

    select_points([{"customdata": [1]}], "box")
    updated_first, updated_second = app.get("plotly_chart")
    assert updated_first.proto.id == originating_id
    assert updated_first.proto.spec == first.proto.spec
    assert updated_second.proto.id != second.proto.id
    assert json.loads(updated_second.proto.spec)["data"][0]["selectedpoints"] == [1]

    lasso = [{"curve_number": 0, "point_number": 2}]
    select_points(lasso, "lasso")
    assert app.get("plotly_chart")[0].proto.id == originating_id
    bins = next(w for w in app.number_input if w.label == "Nombre de classes")
    assert bins.value == 10
    bins.set_value(23)
    select_points(lasso, "lasso")
    next(w for w in app.selectbox if w.label == "Variable à décrire").set_value("oxygene")
    select_points(lasso, "lasso")
    assert app.number_input(key=bins.key).value == 23
    assert app.multiselect(key=variables.key).value == ["debit", "oxygene"]
    assert app.get("plotly_chart")[0].proto.id == originating_id
    next(w for w in app.text_input if w.label == "Nom du nouveau groupe").set_value("Régime test")
    next(w for w in app.button if w.label == "Enregistrer le groupe").click().run()

    key = observation_source_key(source, None, None)
    (group,) = load_observation_groups(tmp_path, key).groups
    assert (group.name, group.rows) == ("Régime test", [2])
    assert app.session_state[f"observation_selection_{key}"] == ()
    assert next(w for w in app.color_picker if w.label == "Couleur").value != group.color

    app.radio(key="series_mark").set_value("Courbes")
    app.radio(key="series_layout").set_value("Superposer les variables (axe Y commun)").run()
    (chart,) = app.get("plotly_chart")
    traces = json.loads(chart.proto.spec)["data"]
    assert sum(trace["mode"] == "lines" for trace in traces) == 2
    assert app.multiselect(key=variables.key).value == ["debit", "oxygene"]
    assert not app.exception and not app.error


def test_saved_energy_project_renders_all_steps_and_reopens(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "sample-project"
    run_sanitized_walkthrough(project)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=45).run()

    assert app.radio(key="workspace_radio").value == "Analyse énergétique"
    assert app.radio(key="energy_step").value == "Données et préparation"
    for step in ("Données et préparation", "Modèles OLS et PLS", "Résultats et export"):
        app.radio(key="energy_step").set_value(step).run(timeout=45)
        assert not app.exception
        assert [item.value for item in app.title] == [step]
        if step == "Données et préparation":
            markdown = [item.value for item in app.markdown]
            assert any("Revue distincte des drapeaux persistés" in item for item in markdown)
            assert any("Lignes repérées" in item for item in markdown)
            assert "target_energy_mwh" not in app.selectbox(key="new_feature_input_1").options
            assert "target_energy_mwh" in app.selectbox(key="new_flag_column").options

    assert len(app.dataframe) >= 10
    assert len(app.get("download_button")) == 2
    assert any("Hydro-Québec method review required" in item.value for item in app.warning)

    reopened = AppTest.from_file(str(_app()), default_timeout=45).run()
    reopened.radio(key="energy_step").set_value("Résultats et export").run(timeout=45)
    assert not reopened.exception
    assert len(reopened.get("download_button")) == 2
    assert any("Candidat exemple assaini" in item.value for item in reopened.caption)


def test_reopen_hydrates_every_nondefault_preparation_setting(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "nondefault-project"
    _nondefault_project(project)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))

    app = AppTest.from_file(str(_app()), default_timeout=30).run()

    assert len(app.exception) == 0
    assert app.text_input(key="csv_delimiter").value == ";"
    assert app.selectbox(key="csv_decimal").value == ","
    assert app.text_input(key="csv_encoding").value == "utf-8"
    assert app.number_input(key="csv_header_row").value == 0
    assert app.selectbox(key="timestamp_column").value == "horodatage"
    assert app.selectbox(key="target_column").value == "energie"
    assert app.multiselect(key="process_columns").value == ["procede_b", "procede_a"]
    assert app.selectbox(key=_column_key("process_operation", "procede_b")).value == "max"
    assert app.text_input(key=_column_key("process_unit", "procede_b")).value == "t/h"
    assert app.selectbox(key=_column_key("process_operation", "procede_a")).value == "sum"
    assert app.text_input(key=_column_key("process_unit", "procede_a")).value == "kg"
    assert app.selectbox(key="quantity_kind").value == "Énergie déjà intégrée par intervalle"
    assert app.selectbox(key="timestamp_role").value == "interval_end"
    assert app.selectbox(key="source_unit").value == "kWh"
    assert app.text_input(key="source_timezone").value == "America/Vancouver"
    assert app.text_input(key="plant_timezone").value == "America/Vancouver"
    assert app.time_input(key="plant_day_start").value == time(6, 30)
    assert app.selectbox(key="prepared_frequency").value == "Horaire"
    assert app.selectbox(key="ambiguous_time_policy").value == "second"
    assert app.selectbox(key="nonexistent_time_policy").value == "shift_backward"
    assert app.slider(key="completeness_threshold").value == 0.8
    assert app.checkbox(key="use_nominal_interval").value is True
    assert app.number_input(key="nominal_interval_minutes").value == 30
    assert app.checkbox(key="use_maximum_gap").value is True
    assert app.number_input(key="maximum_gap_minutes").value == 45
    assert app.selectbox(key="duplicate_policy").value == "keep_last"
    assert app.selectbox(key="negative_energy_policy").value == "error"
    assert app.selectbox(key="last_interval_policy").value == "exclude"
    assert app.checkbox(key="drop_incomplete_periods").value is True
    assert app.text_input(key="project_name").value == "projet-non-defaut"

    app.text_area(key="project_description").set_value(
        "Configuration non standard sauvegardée puis modifiée"
    ).run()
    app.button(key="run_preparation_button").click().run(timeout=45)

    assert len(app.exception) == 0
    reopened_recipe = discover_project(project).preparation_recipe
    assert reopened_recipe is not None
    assert reopened_recipe.description == "Configuration non standard sauvegardée puis modifiée"
    assert reopened_recipe.target.quantity_kind.value == "interval_energy"
    assert reopened_recipe.target.timestamp_role.value == "interval_end"
    assert reopened_recipe.target.source_unit.value == "kWh"
    assert reopened_recipe.time.plant_timezone == "America/Vancouver"
    assert reopened_recipe.time.plant_day_start == time(6, 30)
    assert reopened_recipe.aggregation.frequency == Frequency.HOURLY
    assert reopened_recipe.aggregation.completeness_threshold == 0.8
    assert reopened_recipe.quality.duplicate_policy.value == "keep_last"
    assert reopened_recipe.quality.negative_energy_policy.value == "error"
    assert reopened_recipe.quality.drop_incomplete_periods is True


def test_reopen_hydrates_saved_xlsx_sheet_before_mapping(tmp_path: Path, monkeypatch) -> None:
    project = tmp_path / "xlsx-project"
    _xlsx_project(project)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))

    app = AppTest.from_file(str(_app()), default_timeout=30).run()

    assert len(app.exception) == 0
    assert app.selectbox(key="source_sheet").value == "Deuxieme"
    assert app.selectbox(key="timestamp_column").value == "horodatage"
    assert app.selectbox(key="target_column").value == "puissance"
    assert app.multiselect(key="process_columns").value == ["production"]


def test_malformed_startup_project_is_preserved_with_recovery_guidance(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "malformed-project"
    project.mkdir()
    project_file = project / "project.json"
    original = b'{"schema_version": "0.1", broken'
    project_file.write_bytes(original)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))

    app = AppTest.from_file(str(_app()), default_timeout=30).run()

    assert len(app.exception) == 0
    assert any("project.json" in item.value for item in app.error)
    assert any(item.key == "open_project_button" for item in app.button)
    assert not any(item.key == "project_path_input" for item in app.text_input)
    assert project_file.read_bytes() == original


def test_project_switch_clears_source_preparation_and_model_state(
    tmp_path: Path, monkeypatch
) -> None:
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    run_sanitized_walkthrough(project_a)
    source_b = _nondefault_project(
        project_b,
        "projet-b-isole",
        duplicate_policy="aggregate",
        duplicate_aggregation="max",
    )
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(tmp_path))
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project_a))
    app = AppTest.from_file(str(_app()), default_timeout=45).run()
    app.radio(key="energy_step").set_value("Modèles OLS et PLS").run(timeout=45)
    assert len(app.exception) == 0
    assert app.multiselect(key="model_terms").value

    app.button(key="open_project_button").click().run(timeout=45)
    projects = app.selectbox(key="project_to_open")
    assert set(projects.options) == {project_a.name, project_b.name}
    projects.set_value(project_b.name)
    app.button(key="confirm_open_project").click().run()

    assert len(app.exception) == 0
    assert [item.value for item in app.title] == ["Données et préparation"]
    assert not any(item.key == "model_terms" for item in app.get("multiselect"))
    assert app.selectbox(key="quantity_kind").value == "Énergie déjà intégrée par intervalle"
    assert app.selectbox(key=_column_key("process_operation", "procede_b")).value == "max"
    assert app.selectbox(key="duplicate_policy").value == "aggregate"
    assert app.selectbox(key="duplicate_aggregation").value == "max"
    assert any(source_b.name in item.value for item in app.caption)
    assert Path(app.session_state["active_project_root"]) == project_b


def test_real_fit_button_saves_and_navigates_without_session_state_error(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "fit-through-ui"
    run_sanitized_walkthrough(project)
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=45).run()
    app.radio(key="energy_step").set_value("Modèles OLS et PLS").run(timeout=45)
    app.text_input(key="candidate_name").set_value("Candidat ajusté par l'interface").run()

    app.button(key="fit_models_button").click().run(timeout=45)

    assert len(app.exception) == 0
    assert [item.value for item in app.title] == ["Résultats et export"]
    assert len(discover_project(project).history) == 4
    assert len(app.get("download_button")) == 2


def test_results_show_recovery_message_for_missing_candidate_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "damaged-candidate"
    walkthrough = run_sanitized_walkthrough(project)
    (walkthrough.candidate.directory / "pls_terms.parquet").unlink()
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=45).run()

    app.radio(key="energy_step").set_value("Résultats et export").run(timeout=45)

    assert len(app.exception) == 0
    assert any("artefact sauvegardé est absent" in item.value for item in app.error)
    assert any("aucun réajustement automatique" in item.value for item in app.error)


def test_flag_exclusion_requires_persisted_review_and_date_end_includes_last_period(
    tmp_path: Path, monkeypatch
) -> None:
    project = tmp_path / "flag-review-gate"
    walkthrough = run_sanitized_walkthrough(project)
    run_features_and_filters(project, [], [], [])
    monkeypatch.setenv("PLANTMV_PROJECT_PATH", str(project))
    app = AppTest.from_file(str(_app()), default_timeout=45).run()

    app.selectbox(key="new_filter_operation").set_value("Exclure un drapeau revu").run()
    assert len(app.exception) == 0
    assert app.button(key="add_filter_button").disabled is True
    assert any("Exécutez d'abord la recette de drapeau" in item.value for item in app.warning)

    app.selectbox(key="new_filter_operation").set_value("Plage de dates").run()
    final_end = pd.Timestamp(walkthrough.preparation.prepared["period_end_utc"].iloc[-1])
    assert app.selectbox(key="new_filter_end").options[-1] == final_end.isoformat()


def test_project_home_creates_reopens_and_cancels_in_the_catalog(
    tmp_path: Path, monkeypatch
) -> None:
    catalog = tmp_path / "Mes projets"
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(catalog))
    app = AppTest.from_file(str(_app()), default_timeout=30).run()
    assert not app.exception
    assert not any(widget.key == "workspace_radio" for widget in app.radio)
    assert not any(widget.key == "project_path_input" for widget in app.text_input)
    assert not any(widget.key == "sample_workflow_button" for widget in app.button)

    name = "Essai chaudière"
    project = catalog / name
    app.button(key="create_project_button").click().run()
    app.text_input(key="new_project_name").set_value(name)
    next(button for button in app.button if button.label == "Annuler").click().run()
    assert not project.exists()
    assert not any(widget.key == "new_project_name" for widget in app.text_input)

    app.button(key="create_project_button").click().run()
    app.text_input(key="new_project_name").set_value(name)
    app.button(key="confirm_create_project").click().run()
    assert not app.exception
    assert project.is_dir()
    menu = app.radio(key="workspace_radio")
    assert menu.value == "Analyse multivariée"
    assert set(menu.options) == {
        "Analyse multivariée",
        "Modélisation prédictive",
        "Surveillance",
        "Analyse énergétique",
    }
    assert any(item.value == name for item in app.sidebar.text)
    assert not any(item.value == str(project) for item in app.sidebar.text)
    app.radio(key="workspace_radio").set_value("Analyse énergétique").run()
    assert app.radio(key="energy_step").value == "Données et préparation"
    assert any(
        item.proto.component_name == "plantmv_tutorial_window"
        for item in app.sidebar.get("bidi_component")
    )
    assert not (project / "project.json").exists()

    # An empty project must survive a new browser session and appear by name.
    app = AppTest.from_file(str(_app()), default_timeout=30).run()
    app.button(key="open_project_button").click().run()
    projects = app.selectbox(key="project_to_open")
    assert projects.options == [name]
    projects.set_value(name)
    app.button(key="confirm_open_project").click().run()
    assert not app.exception
    assert Path(app.session_state["active_project_root"]) == project
    assert app.radio(key="workspace_radio").value == "Analyse multivariée"

    app.button(key="open_project_button").click().run()
    next(button for button in app.button if button.label == "Annuler").click().run()
    assert Path(app.session_state["active_project_root"]) == project
    assert not any(widget.key == "project_to_open" for widget in app.selectbox)


def test_new_project_rejects_collisions_and_paths(tmp_path: Path, monkeypatch) -> None:
    catalog = tmp_path / "catalogue"
    occupied = catalog / "Projet existant"
    occupied.mkdir(parents=True)
    sentinel = occupied / "à conserver.txt"
    sentinel.write_text("mesures", encoding="utf-8")
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(catalog))

    for invalid in (occupied.name, "../hors-catalogue", str(tmp_path / "absolu")):
        app = AppTest.from_file(str(_app()), default_timeout=30).run()
        app.button(key="create_project_button").click().run()
        app.text_input(key="new_project_name").set_value(invalid)
        app.button(key="confirm_create_project").click().run()
        assert not app.exception
        assert app.error
        assert not any(widget.key == "workspace_radio" for widget in app.radio)
    assert sentinel.read_text(encoding="utf-8") == "mesures"
    assert list(occupied.iterdir()) == [sentinel]
    assert not (tmp_path / "hors-catalogue").exists()
    assert not (tmp_path / "absolu").exists()


def test_named_analyses_keep_independent_settings_after_reopening(
    tmp_path: Path, monkeypatch
) -> None:
    catalog = tmp_path / "catalogue"
    monkeypatch.setenv("PLANTMV_PROJECTS_DIR", str(catalog))
    monkeypatch.delenv("PLANTMV_PROJECT_PATH", raising=False)
    app = AppTest.from_file(str(_app()), default_timeout=40).run()
    app.button(key="create_project_button").click().run()
    app.text_input(key="new_project_name").set_value("Chaudière")
    app.button(key="confirm_create_project").click().run()
    output = BytesIO()
    pd.DataFrame(
        {
            "Time": pd.date_range("2025-04-01", periods=6, freq="h"),
            "Débit": [15, 27, 20, 13, 36, 13],
            "Vapeur": [21, 25, 19, 38, 31, 20],
            "SO2": [3, 7, 6, 2, 1, 5],
            "Oxygène": [2, 8, 4, 1, 3, 9],
        }
    ).to_excel(output, sheet_name="Mesures", index=False)
    app.file_uploader(key="source_upload").upload(
        "chaudiere.xlsx",
        output.getvalue(),
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ).run()
    app.button(key="save_source_button").click().run()
    app.selectbox(key="pca_source").set_value(str(data_directory() / "chaudiere.xlsx")).run()

    def add_analysis(name: str, variables: list[str]) -> None:
        panel = next(item for item in app.expander if item.label == "Nouvelle analyse")
        panel.radio[0].set_value("Choisir les variables").run()
        panel = next(item for item in app.expander if item.label == "Nouvelle analyse")
        panel.text_input[0].set_value(name)
        panel.multiselect[0].set_value(variables)
        next(w for w in panel.button if w.label == "Créer l’analyse").click().run()
        assert not app.exception and not app.error

    add_analysis("Production", ["Débit", "Vapeur"])
    next(w for w in app.radio if w.label == "Espace de l’analyse").set_value("Prétraitement").run()
    next(w for w in app.selectbox if w.label == "Opération").set_value("Bornes fixes").run()
    next(w for w in app.selectbox if w.label == "Variable").set_value("Débit")
    next(w for w in app.number_input if w.label == "Limite inférieure").set_value(14.0)
    next(w for w in app.text_input if w.label == "Motif du rognage").set_value("Débit en marche")
    next(w for w in app.button if w.label == "Ajouter les bornes fixes").click().run()
    next(w for w in app.button if w.label == "Revenir à la feuille").click().run()
    assert next(w for w in app.radio if w.label == "Données à afficher").value == "Préparées"
    open_view(app, "Séries temporelles")
    next(w for w in app.radio if w.label == "Données à afficher").set_value("Préparées").run()
    measure = next(w for w in app.multiselect if w.label == "Variables à tracer")
    measure.set_value(["Vapeur"]).run()
    start = datetime(2025, 4, 1, 1)
    next(w for w in app.datetime_input if w.label == "Début").set_value(start).run()
    next(w for w in app.number_input if w.label == "Y minimum").set_value(10.0).run()
    next(w for w in app.number_input if w.label == "Nombre de classes").set_value(17).run()
    next(w for w in app.multiselect if w.label == "Variables à filtrer par valeur").set_value(
        ["Vapeur"]
    ).run()
    next(w for w in app.number_input if w.label == "Maximum de Vapeur").set_value(35.0).run()
    chart = app.get("plotly_chart")[0]
    states = app._tree.get_widget_states()
    states.widgets.add(
        id=chart.proto.id,
        string_value=json.dumps(
            {"selection": {"points": [{"customdata": [2]}], "box": [{"x": [], "y": []}]}}
        ),
    )
    app._run(states)
    next(w for w in app.text_input if w.label == "Nom du nouveau groupe").set_value("Débit stable")
    next(w for w in app.button if w.label == "Enregistrer le groupe").click().run()

    add_analysis("Fumées", ["SO2", "Oxygène"])
    assert sheet_kind(app) == "custom"
    open_view(app, "ACP")
    variables = next(w for w in app.multiselect if w.label == "Variables de l’ACP")
    assert set(variables.options) == {"SO2", "Oxygène"}
    assert next(w for w in app.radio if w.label == "Données à afficher").value == "Brutes"
    assert (
        next(w for w in app.multiselect if w.label == "Variables à filtrer par valeur").value == []
    )
    assert (
        "Débit stable"
        not in next(w for w in app.multiselect if w.label == "Groupes masqués").options
    )
    assert not list((catalog / "Chaudière" / "source").glob("*.xlsx"))
    next(w for w in app.radio if w.label == "Espace de l’analyse").set_value("Prétraitement").run()
    assert all(w.label != "Rognage à modifier" for w in app.selectbox)

    reopened = AppTest.from_file(str(_app()), default_timeout=40).run()
    reopened.button(key="open_project_button").click().run()
    reopened.selectbox(key="project_to_open").set_value("Chaudière")
    reopened.button(key="confirm_open_project").click().run()
    assert not reopened.exception and not reopened.error
    assert "Active" in next(w for w in reopened.button if "**Fumées**" in w.label).label
    next(w for w in reopened.button if "**Production**" in w.label).click().run()
    assert not reopened.exception and not reopened.error
    assert sheet_kind(reopened) == "grid"
    assert next(w for w in reopened.radio if w.label == "Données à afficher").value == "Préparées"
    lines = next(w for w in reopened.multiselect if w.label == "Variables à tracer")
    assert lines.value == ["Vapeur"]
    assert set(lines.options) == {"Débit", "Vapeur"}
    assert next(w for w in reopened.datetime_input if w.label == "Début").value == start
    assert next(w for w in reopened.number_input if w.label == "Y minimum").value == 10
    assert next(w for w in reopened.number_input if w.label == "Nombre de classes").value == 17
    stats = next(
        widget.value.set_index("Groupe")
        for widget in reopened.dataframe
        if "Écart médian absolu" in widget.value
    )
    assert stats["Effectif"].to_dict() == {
        "Ensemble des observations": 3,
        "Sans groupe": 2,
        "Débit stable": 1,
    }
    assert stats.loc["Ensemble des observations", "Écart médian absolu"] == 6
    assert stats.loc["Ensemble des observations", "Variance"] == 36
    assert next(w for w in reopened.number_input if w.label == "Maximum de Vapeur").value == 35
    traces = json.loads(reopened.get("plotly_chart")[0].proto.spec)["data"]
    group = next(trace for trace in traces if trace["name"] == "Débit stable")
    assert pd.to_datetime(group["x"]).tolist() == [datetime(2025, 4, 1, 2)]
    next(w for w in reopened.radio if w.label == "Espace de l’analyse").set_value(
        "Prétraitement"
    ).run()
    rules = next(w for w in reopened.selectbox if w.label == "Rognage à modifier")
    assert len(rules.options) == 1 and "Débit en marche" in rules.options[0]
