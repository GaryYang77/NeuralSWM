# -*- coding: utf-8 -*-
"""Convert a Torch UNetParameterization checkpoint to a portable JAX .npz tree.

The output .npz is a pure NumPy archive and can be loaded by JAX-only inference
without importing torch.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from weight_portability import (
    UNET_PARAMETERIZATION_C5_MAPPING,
    load_torch_state_dict,
    save_jax_npz,
    strip_torch_compile_prefix,
    torch_state_dict_to_jax_tree,
)


def _extract_unet_parameterization_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    normalized = strip_torch_compile_prefix(state_dict)
    for prefix in ("parameterization.", ""):
        unet_state = {
            key[len(prefix) :]: value
            for key, value in normalized.items()
            if key.startswith(f"{prefix}unet.")
        }
        if unet_state:
            return unet_state
    raise ValueError("Torch checkpoint does not contain parameterization.unet / unet weights")


def _parse_args():
    parser = argparse.ArgumentParser(description="Convert Torch UNetParameterization .pth/.pt weights to portable JAX .npz")
    parser.add_argument("--checkpoint", required=True, help="Torch .pth/.pt checkpoint path")
    parser.add_argument("--output", required=True, help="Output .npz path")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    checkpoint = Path(args.checkpoint)
    output = Path(args.output)

    state_dict = load_torch_state_dict(checkpoint)
    unet_state = _extract_unet_parameterization_state_dict(state_dict)
    jax_tree, report = torch_state_dict_to_jax_tree(
        unet_state,
        UNET_PARAMETERIZATION_C5_MAPPING,
        return_report=True,
    )
    save_jax_npz(jax_tree, output)
    print(f"Converted {len(report.converted)} tensors")
    print(f"Saved portable JAX weights to: {output}")


if __name__ == "__main__":
    main()
