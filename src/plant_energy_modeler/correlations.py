"""Pearson correlations with a separate finite-observation count for every pair."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from numbers import Real

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype, is_object_dtype


def correlation_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract measured quantities while keeping the row order and the source intact.

    A historian export can interleave numeric Excel cells and textual quality
    messages in the same signal. CSV readers can return an entire such column
    as strings. Keep its usable readings for pairwise deletion.
    """
    measurements: dict[str, pd.Series] = {}
    for name, values in frame.items():
        if is_bool_dtype(values) or is_complex_dtype(values):
            continue
        if is_numeric_dtype(values):
            measurements[name] = values
            continue
        if not (is_object_dtype(values) or isinstance(values.dtype, pd.StringDtype)):
            continue
        present = values.dropna()
        if present.empty:
            continue
        genuine_numbers = any(
            isinstance(value, (Real, Decimal)) and not isinstance(value, (bool, np.bool_))
            for value in present
        )
        if not genuine_numbers:
            # A text category or a zero-padded code is not a measurement. For text
            # exports only infer a mixed signal when all invalid cells are quality codes.
            parsed = pd.to_numeric(present, errors="coerce")
            invalid = present[parsed.isna()]
            if invalid.empty or not parsed.notna().any():
                continue
            quality = (
                invalid.astype(str)
                .str.strip()
                .str.fullmatch(
                    r"(?i:error!?|#(?:n/a|div/0!|value!|num!|ref!|null!|name\?)|\[-\d+\]\s+.+)"
                )
            )
            if not quality.all():
                continue
        # pd.to_numeric accepts bools as 0/1. They are not process readings in a mixed column.
        is_flag = values.map(lambda value: isinstance(value, (bool, np.bool_)))
        measurements[name] = pd.to_numeric(values.mask(is_flag), errors="coerce")
    return pd.DataFrame(measurements, index=frame.index)


@dataclass(frozen=True)
class PearsonMatrix:
    coefficients: pd.DataFrame
    counts: pd.DataFrame


def pairwise_pearson(measurements: pd.DataFrame) -> PearsonMatrix:
    finite = measurements.replace([np.inf, -np.inf], np.nan)
    present = finite.notna().astype("int64")
    return PearsonMatrix(finite.corr(method="pearson", min_periods=2), present.T @ present)


def reference_pearson(measurements: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Compute only the requested column of the Pearson matrix, including its diagonal."""
    finite = measurements.replace([np.inf, -np.inf], np.nan)
    paired = finite.loc[finite[reference].notna()]
    counts = paired.count()
    coefficients = []
    for name in paired:
        columns = [reference] if name == reference else [reference, name]
        coefficients.append(paired[columns].corr(method="pearson", min_periods=2).iat[0, -1])
    return pd.DataFrame({"r": coefficients, "n": counts}).rename_axis("variable")
