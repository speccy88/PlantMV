from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from plant_energy_modeler.errors import ConfigurationError
from plant_energy_modeler.model_config import (
    DEFAULT_MODEL_TERM_LIMIT,
    ModelRunRecipe,
    SplitKind,
    load_model_recipe,
)


def model_recipe_payload(
    *,
    model_terms: list[str] | None = None,
    model_term_limit: int | None = None,
    split: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "0.1",
        "project_name": "test-model",
        "created_at": "2026-08-31T12:00:00Z",
        "application_version": "test",
        "prepared_features_path": "artifacts/prepared_features.parquet",
        "included_rows_path": "artifacts/included_rows.parquet",
        "feature_recipe_path": "recipes/features.json",
        "filter_recipe_path": "recipes/filters.json",
        "target_column": "energy_mwh",
        "model_terms": model_terms or ["production"],
        "prepared_frequency": "daily",
        "split": split
        or {
            "kind": "cutoff",
            "cutoff_utc": "2026-07-01T00:00:00Z",
        },
        "pls_components": 1,
    }
    if model_term_limit is not None:
        payload["model_term_limit"] = model_term_limit
    return payload


def test_model_term_limit_defaults_to_five_and_accepts_five_terms() -> None:
    terms = [f"x_{index}" for index in range(DEFAULT_MODEL_TERM_LIMIT)]

    recipe = ModelRunRecipe.model_validate(model_recipe_payload(model_terms=terms))

    assert recipe.model_term_limit == 5
    assert recipe.model_terms == terms


def test_more_than_five_terms_requires_an_explicit_saved_override() -> None:
    terms = [f"x_{index}" for index in range(DEFAULT_MODEL_TERM_LIMIT + 1)]

    with pytest.raises(ValidationError, match="selected 6 model terms"):
        ModelRunRecipe.model_validate(model_recipe_payload(model_terms=terms))

    recipe = ModelRunRecipe.model_validate(
        model_recipe_payload(model_terms=terms, model_term_limit=6)
    )
    serialized = recipe.model_dump(mode="json")

    assert recipe.model_terms == terms
    assert serialized["model_term_limit"] == 6


@pytest.mark.parametrize(
    "invalid",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        "inf",
        "Infinity",
        "1e9999",
        Decimal("Infinity"),
    ],
)
@pytest.mark.parametrize("field_name", ["relative", "absolute"])
def test_replay_tolerances_must_be_finite(field_name: str, invalid: object) -> None:
    payload = model_recipe_payload()
    payload["replay_tolerance"] = {
        "relative": 1e-9,
        "absolute": 1e-12,
        field_name: invalid,
    }

    with pytest.raises(ValidationError, match="replay tolerances must be finite"):
        ModelRunRecipe.model_validate(payload)


@pytest.mark.parametrize(
    ("split", "message"),
    [
        ({"kind": "cutoff"}, "cutoff split requires cutoff_utc"),
        (
            {
                "kind": "cutoff",
                "cutoff_utc": "2026-07-01T00:00:00Z",
                "train_start_utc": "2026-01-01T00:00:00Z",
            },
            "cutoff split cannot contain explicit range boundaries",
        ),
        (
            {"kind": "cutoff", "cutoff_utc": "2026-07-01T00:00:00"},
            "must include a UTC offset",
        ),
        (
            {
                "kind": "explicit_ranges",
                "train_start_utc": "2026-01-01T00:00:00Z",
                "train_end_utc": "2026-06-01T00:00:00Z",
                "validation_start_utc": "2026-07-01T00:00:00Z",
            },
            "explicit_ranges requires",
        ),
        (
            {
                "kind": "explicit_ranges",
                "cutoff_utc": "2026-07-01T00:00:00Z",
                "train_start_utc": "2026-01-01T00:00:00Z",
                "train_end_utc": "2026-06-01T00:00:00Z",
                "validation_start_utc": "2026-07-01T00:00:00Z",
                "validation_end_utc": "2026-08-01T00:00:00Z",
            },
            "explicit_ranges split cannot contain cutoff_utc",
        ),
        (
            {
                "kind": "explicit_ranges",
                "train_start_utc": "2026-06-01T00:00:00Z",
                "train_end_utc": "2026-01-01T00:00:00Z",
                "validation_start_utc": "2026-07-01T00:00:00Z",
                "validation_end_utc": "2026-08-01T00:00:00Z",
            },
            "train_end_utc must be later",
        ),
        (
            {
                "kind": "explicit_ranges",
                "train_start_utc": "2026-01-01T00:00:00Z",
                "train_end_utc": "2026-07-15T00:00:00Z",
                "validation_start_utc": "2026-07-01T00:00:00Z",
                "validation_end_utc": "2026-08-01T00:00:00Z",
            },
            "must not overlap",
        ),
        (
            {
                "kind": "explicit_ranges",
                "train_start_utc": "2026-01-01T00:00:00Z",
                "train_end_utc": "2026-06-01T00:00:00Z",
                "validation_start_utc": "2026-08-01T00:00:00Z",
                "validation_end_utc": "2026-07-01T00:00:00Z",
            },
            "validation_end_utc must be later",
        ),
    ],
)
def test_invalid_chronological_split_contracts_are_rejected(
    split: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ModelRunRecipe.model_validate(model_recipe_payload(split=split))


def test_explicit_ranges_allow_a_declared_gap_and_use_half_open_boundaries() -> None:
    recipe = ModelRunRecipe.model_validate(
        model_recipe_payload(
            split={
                "kind": "explicit_ranges",
                "train_start_utc": "2026-01-01T00:00:00-05:00",
                "train_end_utc": "2026-06-01T00:00:00-04:00",
                "validation_start_utc": "2026-07-01T00:00:00-04:00",
                "validation_end_utc": "2026-08-01T00:00:00-04:00",
            }
        )
    )

    assert recipe.split.kind == SplitKind.EXPLICIT_RANGES
    assert recipe.split.train_end_utc < recipe.split.validation_start_utc


def test_saved_wrapper_loading_resolves_all_relative_paths_from_wrapper_directory(
    tmp_path: Path,
) -> None:
    run_directory = tmp_path / "runs" / "candidate-001"
    run_directory.mkdir(parents=True)
    absolute_filter_path = tmp_path / "shared" / "filters.json"
    payload = model_recipe_payload()
    payload["filter_recipe_path"] = str(absolute_filter_path)
    wrapper_path = run_directory / "model_run.json"
    wrapper_path.write_text(
        json.dumps({"recipe": payload, "result": {"status": "complete"}}),
        encoding="utf-8",
    )

    recipe = load_model_recipe(wrapper_path)

    assert (
        recipe.prepared_features_path
        == (run_directory / "artifacts" / "prepared_features.parquet").resolve()
    )
    assert (
        recipe.included_rows_path
        == (run_directory / "artifacts" / "included_rows.parquet").resolve()
    )
    assert recipe.feature_recipe_path == (run_directory / "recipes" / "features.json").resolve()
    assert recipe.filter_recipe_path == absolute_filter_path


def test_direct_recipe_loading_uses_the_same_relative_path_contract(tmp_path: Path) -> None:
    recipe_path = tmp_path / "candidate.json"
    recipe_path.write_text(json.dumps(model_recipe_payload()), encoding="utf-8")

    recipe = load_model_recipe(recipe_path)

    assert (
        recipe.prepared_features_path
        == (tmp_path / "artifacts" / "prepared_features.parquet").resolve()
    )


def test_model_run_wrapper_schema_must_match_embedded_recipe(tmp_path: Path) -> None:
    wrapper_path = tmp_path / "model_run.json"
    wrapper_path.write_text(
        json.dumps(
            {
                "schema_version": "999.0",
                "artifact_kind": "model_run",
                "recipe": model_recipe_payload(),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ConfigurationError,
        match=r"model_run wrapper schema_version must be '0\.1'",
    ):
        load_model_recipe(wrapper_path)
