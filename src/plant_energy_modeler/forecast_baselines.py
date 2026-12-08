"""Direct regularized regressions and training-only seasonal forecast error scales."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

type Matrix = NDArray[np.float64]


def direct_regression(
    values: Matrix,
    train: NDArray[np.intp],
    test: NDArray[np.intp],
    horizons: NDArray[np.intp],
    context_length: int,
    *,
    method: Literal["ridge", "elastic_net"],
    ridge_alpha: float,
    elastic_alpha: float,
    elastic_l1_ratio: float,
) -> Matrix:
    """Fit one direct forecast per horizon, using only designated training contexts and labels."""
    windows = np.lib.stride_tricks.sliding_window_view(values, context_length)
    # Indexing the shared window view materializes only the eligible training contexts.
    x_train = windows[train - context_length + 1]
    x_scaler = StandardScaler(copy=False).fit(x_train)
    x_scaler.transform(x_train)
    y_train = values[train[:, None] + horizons]
    y_scaler = StandardScaler(copy=False).fit(y_train)
    y_scaler.transform(y_train)
    if method == "ridge":
        ridge = Ridge(alpha=ridge_alpha).fit(x_train, y_train)
    else:
        # Each horizon has its own coefficients. Constant targets have their exact mean as
        # prediction and do not require a coordinate-descent fit with a zero stopping tolerance.
        models = {
            i: ElasticNet(alpha=elastic_alpha, l1_ratio=elastic_l1_ratio, max_iter=10000).fit(
                x_train, y_train[:, i]
            )
            for i in range(len(horizons))
            if y_scaler.var_[i] > 0
        }
    prediction = np.zeros((len(test), len(horizons)), dtype=np.float64)
    for start in range(0, len(test), 256):
        indices = test[start : start + 256]
        x_test = x_scaler.transform(windows[indices - context_length + 1])
        block = prediction[start : start + len(indices)]
        if method == "ridge":
            block[:] = np.asarray(ridge.predict(x_test)).reshape(block.shape)
        else:
            for i, model in models.items():
                block[:, i] = model.predict(x_test)
    return np.asarray(y_scaler.inverse_transform(prediction), dtype=np.float64)


def seasonal_error_scale(
    dates: pd.DatetimeIndex,
    values: Matrix,
    cadence: pd.Timedelta,
    period: int,
) -> tuple[float | None, int]:
    """Mean absolute seasonal-naive error on finite pairs with exactly the specified lag."""
    if len(dates) < 2 or period > (dates[-1] - dates[0]) // cadence:
        return None, 0
    lag = period * cadence
    start = dates.searchsorted(dates[0] + lag)
    current = values[start:]
    previous_pos = dates.get_indexer(dates[start:] - lag)
    paired = previous_pos >= 0
    previous = values[previous_pos[paired]]
    current = current[paired]
    finite = np.isfinite(current) & np.isfinite(previous)
    count = int(finite.sum())
    if not count:
        return None, 0
    return float(np.mean(abs(current[finite] - previous[finite]))), count
