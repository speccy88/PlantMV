import base64

import numpy as np
import pandas as pd

from browser_inference_view import _batch
from plant_energy_modeler.exercise_predictive import PredictiveArtifact


def test_browser_batch_centers_before_cast_and_keeps_missing_observation_ids():
    artifact = PredictiveArtifact(
        kind="ridge",
        target="y",
        predictors=["x", "w"],
        x_center=[1e9, 20],
        x_scale=[0.25, 8],
        y_center=0,
        y_scale=4,
        coefficients=[2, -0.5],
        intercept=-2e9 + 10,
    )
    frame = pd.DataFrame({"x": 1e9 + np.arange(150) / 4, "w": 20.0}, index=np.arange(1000, 1150))
    frame.loc[1001, "w"] = float("inf")
    payload = _batch(artifact, frame)
    x = np.frombuffer(base64.b64decode(payload["input"]), dtype="<f4").reshape(-1, 2)
    result = payload["offset"] + (x @ np.float32(payload["weights"])) * payload["scale"]
    actual = artifact.predict(frame)
    assert payload["ids"] == frame.index.astype(str).tolist()
    assert 1 not in payload["positions"]
    np.testing.assert_allclose(result, actual.dropna())
    assert len(payload["sample"]) == 64
    np.testing.assert_allclose(result[payload["sample"]], payload["reference"])
    missing = _batch(artifact, frame.iloc[[1]])
    assert not missing["positions"] and not missing["reference"]
