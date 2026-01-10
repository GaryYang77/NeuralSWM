import json
from pathlib import Path
from typing import Dict

import torch


def load_input_norm(path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """Load mean/std tensors from JSON and guard zero std.

    Args:
        path: JSON file path containing keys "mean" and "std".
        device: Target device for loaded tensors.
    """
    with open(path, "r") as f:
        data = json.load(f)
    mean = torch.tensor(data["mean"], dtype=torch.float32, device=device)
    std_raw = torch.tensor(data["std"], dtype=torch.float32, device=device)
    std = torch.where(std_raw == 0, torch.ones_like(std_raw), std_raw)
    return {"mean": mean, "std": std}


def save_input_norm(path: str, mean: torch.Tensor, std: torch.Tensor) -> None:
    """Persist mean/std tensors to JSON, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mean": mean.cpu().tolist(), "std": std.cpu().tolist()}
    with open(target, "w") as f:
        json.dump(payload, f)
