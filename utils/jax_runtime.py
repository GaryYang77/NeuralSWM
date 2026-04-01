# -*- coding: utf-8 -*-
"""JAX runtime and device inspection helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.tree_util as jtu
from flax import nnx


def _device_sort_key(device) -> tuple[str, int, int]:
    return (
        getattr(device, "platform", "unknown"),
        int(getattr(device, "process_index", 0)),
        int(getattr(device, "id", 0)),
    )


def _format_device(device) -> str:
    platform = getattr(device, "platform", "unknown")
    device_id = getattr(device, "id", 0)
    if platform == "gpu":
        return f"cuda:{device_id}"
    if platform == "cpu":
        return f"cpu:{device_id}"
    if platform == "tpu":
        return f"tpu:{device_id}"
    return str(device)


def _unique_device_labels(devices: list[Any]) -> list[str]:
    ordered = sorted(devices, key=_device_sort_key)
    labels: list[str] = []
    for device in ordered:
        label = _format_device(device)
        if label not in labels:
            labels.append(label)
    return labels


def model_device_labels(model) -> list[str]:
    devices = []
    for leaf in jtu.tree_leaves(nnx.state(model)):
        candidate = getattr(leaf, "value", leaf)
        if isinstance(candidate, jax.Array):
            try:
                devices.extend(candidate.devices())
            except (AttributeError, TypeError):
                continue
    return _unique_device_labels(devices)


def describe_jax_runtime(model=None) -> str:
    backend = jax.default_backend()
    local_labels = _unique_device_labels(list(jax.local_devices()))
    global_labels = _unique_device_labels(list(jax.devices()))

    parts = [
        f"backend={backend}",
        f"local_devices={local_labels}",
    ]

    if global_labels != local_labels:
        parts.append(f"global_devices={global_labels}")

    if model is not None:
        labels = model_device_labels(model)
        if labels:
            parts.append(f"model_devices={labels}")

    return "JAX runtime: " + ", ".join(parts)


__all__ = ["describe_jax_runtime", "model_device_labels"]