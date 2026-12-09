# ruff: noqa: RUF001
"""Optional DirectML network execution for the pinned Kumo Small regression graph."""

import hashlib
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from plant_energy_modeler.errors import ModelingError

_REPO = "mrfakename/Kumo-Tabular-ONNX"
_REVISION = "0727174f9d3eeccc33845b1a57e4717b3dab926d"
_FILENAME = "onnx/small_regression.onnx"
_SHA256 = "0d792ad9658ee2b6f534eca83522bff209f94bb7ad8d838ca53b3c86df906fff"
_DML = "DmlExecutionProvider"


def _graph_path() -> Path:
    hub = import_module("huggingface_hub")
    path = Path(hub.hf_hub_download(_REPO, _FILENAME, revision=_REVISION, token=False))
    with path.open("rb") as graph:
        if hashlib.file_digest(graph, "sha256").hexdigest() != _SHA256:
            raise ModelingError("L’empreinte du fichier ONNX Kumo Small téléchargé est incorrecte.")
    return path


def directml_session() -> tuple[Any, str]:
    try:
        ort = import_module("onnxruntime")
    except (ImportError, OSError) as exc:
        raise ModelingError(
            "Installez uv sync --extra ui --extra kumo-directml sous Windows x64 "
            "avec Python 3.12 à 3.14."
        ) from exc
    if _DML not in ort.get_available_providers():
        raise ModelingError(
            "Le fournisseur DirectML est indisponible. Vérifiez la version Windows "
            "d’ONNX Runtime DirectML installée dans l’environnement PlantMV."
        )
    try:
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        session = ort.InferenceSession(
            str(_graph_path()), sess_options=options, providers=[_DML, "CPUExecutionProvider"]
        )
        session.disable_fallback()
        providers = {
            subgraph.ep_name
            for subgraph in session.get_provider_graph_assignment_info()
            if subgraph.get_nodes()
        }
    except ModelingError:
        raise
    except Exception as exc:
        raise ModelingError(f"Initialisation du graphe DirectML impossible ({exc}).") from exc
    if _DML not in providers:
        raise ModelingError(
            "Aucune opération du réseau Kumo n’a été attribuée à DirectML sur cette machine."
        )
    return session, "DirectML + CPU" if "CPUExecutionProvider" in providers else "DirectML"


def predict_onnx(
    session: Any,
    x_context: pd.DataFrame,
    y_context: pd.DataFrame,
    x_query: pd.DataFrame,
    stypes: dict[str, str],
    batch_size: int,
) -> NDArray[np.float64]:
    """Apply the same SDM 0.3.0 recipe, seeded views and output inversion as native inference."""
    try:
        sdm = import_module("sdm")
        torch = import_module("torch")
        execution = import_module("sdm.processing.execution")
        recipe = execution.RecipeExecution(sdm.models.KumoTabular.default_recipe())
        tensor = sdm.TableTensor.from_pandas
        result = []
        with torch.inference_mode():
            (context,) = recipe.fit_transform(
                tensor(x_context, stypes=stypes, device="cpu"),
                tensor(y_context, stypes={y_context.columns[0]: "numerical"}, device="cpu"),
                related_tables=None,
                num_members=1,
                generator=torch.Generator(device="cpu").manual_seed(42),
            )
            mask = np.array(
                [
                    context.input_stypes.get(name) == sdm.Stype.categorical
                    for name in context.x.numerical_columns
                ],
                dtype=bool,
            )
            ctx = context.x.numerical.numpy()
            y = context.y.numerical.squeeze(-1).numpy()
            quantiles = [f"q{i:03d}" for i in range(1, 1000)]
            for start in range(0, len(x_query), batch_size):
                batch = x_query.iloc[start : start + batch_size]
                (query,) = recipe.transform(tensor(batch, stypes=stypes, device="cpu"), None)
                x = np.concatenate((ctx, query.x.numerical.numpy()), axis=0)
                (output,) = session.run(["logits"], {"x": x, "y": y, "categorical_mask": mask})
                if output.shape != (len(batch), 999):
                    raise ModelingError("Dimensions des quantiles ONNX Kumo incorrectes.")
                raw = sdm.TableTensor(
                    columns={"numerical": quantiles}, numerical=torch.from_numpy(output)
                )
                restored = recipe.inverse_transform_target([raw])
                values = recipe.transform_output(list(restored))["q500"].numerical.squeeze(-1)
                if not torch.isfinite(values).all():
                    raise ModelingError("Le graphe ONNX Kumo a renvoyé des médianes invalides.")
                result.append(values.numpy().astype(np.float64))
    except ModelingError:
        raise
    except Exception as exc:
        raise ModelingError(f"Calcul ONNX Kumo interrompu ({exc}).") from exc
    return np.concatenate(result)
