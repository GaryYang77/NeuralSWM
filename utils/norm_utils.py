import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np


def load_input_norm(path: str) -> Dict[str, Union[str, np.ndarray, List[str]]]:
    """Load input normalization stats from JSON.

    Supports two schema formats:

    - Legacy (scale-only):  ``{"scale": [...]}``
    - Mode-aware:           ``{"mode": "minmax"|"scale", "min": [...], "scale": [...], "features": [...]}``

    Returns a dict with keys: ``mode`` (str), ``scale`` (np.ndarray),
    and optionally ``min`` (np.ndarray) and ``features`` (list[str]).
    """
    with open(path, "r") as f:
        data = json.load(f)

    mode = data.get("mode", "scale")

    if "scale" not in data:
        raise ValueError("input norm json missing 'scale' field")

    result: Dict[str, Union[str, np.ndarray, List[str]]] = {
        "mode": mode,
        "scale": np.asarray(data["scale"], dtype=np.float32),
    }

    if "min" in data:
        result["min"] = np.asarray(data["min"], dtype=np.float32)
    elif mode == "minmax":
        raise ValueError("input norm json with mode='minmax' missing 'min' field")

    if "features" in data:
        result["features"] = data["features"]

    return result


def save_input_norm(
    path: str,
    scale: np.ndarray,
    min_vals: Optional[np.ndarray] = None,
    mode: str = "minmax",
    features: Optional[List[str]] = None,
) -> None:
    """Persist input normalization stats to JSON.

    Args:
        path: Output JSON path.
        scale: Per-channel scale array (max - min for minmax, or raw scale for scale mode).
        min_vals: Per-channel min array (required for minmax mode).
        mode: Normalization mode — ``"minmax"`` or ``"scale"``.
        features: Optional list of feature names (for UNet channel-wise norm).
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": mode,
        "scale": np.asarray(scale).tolist(),
    }

    if min_vals is not None:
        payload["min"] = np.asarray(min_vals).tolist()
    elif mode == "minmax":
        raise ValueError("save_input_norm: mode='minmax' requires min_vals")

    if features is not None:
        payload["features"] = features

    with open(target, "w") as f:
        json.dump(payload, f, indent=2)
