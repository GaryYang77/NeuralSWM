import json
from pathlib import Path
from typing import Dict

import torch


def load_input_norm(path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """Load per-channel scale tensor from JSON; zeros are left as-is (should be pre-sanitized)."""
    with open(path, "r") as f:
        data = json.load(f)
    if "scale" not in data:
        raise ValueError("input norm json missing 'scale' field")
    scale = torch.tensor(data["scale"], dtype=torch.float32, device=device)
    return {"scale": scale}


def save_input_norm(path: str, scale: torch.Tensor) -> None:
    """Persist per-channel scale tensor to JSON, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scale": scale.cpu().tolist()}
    with open(target, "w") as f:
        json.dump(payload, f)
