"""Generate the observation-level formula of a frozen PCA model."""

from plant_energy_modeler.exercise_pca import ExploratoryPCA


def pca_formula(model: ExploratoryPCA, metric: str, limit: float | None) -> str:
    """Return a standalone NumPy function parameterized by the frozen PCA."""
    if metric not in {"SPE", "T²"}:
        raise ValueError("Choisissez SPE ou T².")
    if metric == "SPE":
        indicator = (
            "    residu = z - scores @ P.T\n"
            "    tolerance = np.finfo(float).eps * sum(P.shape) * np.linalg.norm(z)\n"
            "    residu[np.abs(residu) <= tolerance] = 0.0\n"
            "    valeur = 0.0 if P.shape[0] == P.shape[1] else float(residu @ residu)"
        )
    else:
        k = len(model.loadings[0])
        indicator = (
            f"    valeurs_propres = np.array({model.eigenvalues[:k]!r})\n"
            "    valeur = float(np.sum(scores**2 / valeurs_propres))"
        )
    return (
        "import numpy as np\n\n"
        f"variables = {model.variables!r}\n"
        f"centre = np.array({model.center!r})\n"
        f"echelle = np.array({model.scale!r})\n"
        f"P = np.array({model.loadings!r})\n"
        f"seuil = {limit!r}\n\n"
        "def surveiller(observation):\n"
        "    x = np.array([observation.get(v, np.nan) for v in variables], dtype=float)\n"
        "    if not np.isfinite(x).all():\n"
        "        return None, None\n"
        "    z = (x - centre) / echelle\n"
        "    scores = z @ P\n"
        f"{indicator}\n"
        "    return valeur, (valeur > seuil if seuil is not None else None)\n"
    )
