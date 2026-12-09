"""Opening the prediction workspace must not import any of its optional engines."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pandas as pd

from plant_energy_modeler.workbench import save_source_snapshot


def test_opening_predictive_workspace_leaves_optional_engines_unloaded(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"Time": pd.date_range("2025-01-01", periods=48, freq="h"), "X": range(48), "Y": range(48)}
    )
    save_source_snapshot(tmp_path, "synthetic.parquet", frame.to_parquet(index=False))
    script = dedent(
        """
        import os
        import sys
        from pathlib import Path
        from streamlit.testing.v1 import AppTest

        engines = {
            "xgboost", "torch", "transformers", "chronos", "huggingface_hub",
            "tsfm_public", "sdm", "onnxruntime",
        }
        app = AppTest.from_file("app.py", default_timeout=30).run()
        assert not app.exception, list(app.exception)
        app.radio(key="workspace_radio").set_value("Modélisation prédictive").run()
        assert not app.exception and not app.error, (list(app.exception), list(app.error))
        assert any(h.value == "Modélisation prédictive" for h in app.title)
        objective = next(w for w in app.radio if w.label == "Objectif")
        objective.set_value("Évaluer Kumo Tabular").run()
        assert not app.exception and not app.error
        assert any(b.label == "Évaluer Kumo sur les observations" for b in app.button)
        assert not engines.intersection(sys.modules), engines.intersection(sys.modules)
        goal = next(w for w in app.radio if w.label == "Quel est votre objectif ?")
        goal.set_value("forecast").run()
        models = next(w for w in app.multiselect if w.label == "Méthodes de prévision")
        models.set_value([
            "Réseau GRU", "Chronos T5 Tiny", "Chronos T5 Tiny ajusté", "Granite TTM R2 ajusté"
        ]).run()
        assert not app.exception and not app.error, (list(app.exception), list(app.error))
        assert "Télécharger Chronos depuis Hugging Face" in [b.label for b in app.button]
        assert not engines.intersection(sys.modules), engines.intersection(sys.modules)
        cache = Path(os.environ["HF_HOME"]) / "hub"
        assert not (cache / "models--nvidia--Kumo-Tabular").exists()
        assert not (cache / "models--amazon--chronos-t5-tiny").exists()
        assert not (cache / "models--ibm-granite--granite-timeseries-ttm-r2").exists()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env={
            **os.environ,
            "PLANTMV_PROJECT_PATH": str(tmp_path),
            "HF_HOME": str(tmp_path / "hub-cache"),
            "HF_HUB_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert completed.returncode == 0, completed.stderr
