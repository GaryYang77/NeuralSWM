# -*- coding: utf-8 -*-
"""JAX batch staging helpers — numpy/jax.Array only pipeline."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import jax
import numpy as np


def _is_torch_tensor_like(value: Any) -> bool:
    """Duck-type check for torch tensors without importing torch."""
    module_name = getattr(type(value), "__module__", "")
    return module_name == "torch" or module_name.startswith("torch.")


def contains_torch_tensors(value: Any) -> bool:
    if _is_torch_tensor_like(value):
        return True
    if isinstance(value, Mapping):
        return any(contains_torch_tensors(item) for item in value.values())
    if isinstance(value, tuple):
        return any(contains_torch_tensors(item) for item in value)
    if isinstance(value, list):
        return any(contains_torch_tensors(item) for item in value)
    return False


def assert_no_torch_tensors(value: Any, *, context: str = "batch") -> None:
    """Raise if *value* contains any torch.Tensor (safety guard)."""
    if contains_torch_tensors(value):
        raise TypeError(
            f"{context} contains torch.Tensor; the JAX-native pipeline "
            "expects numpy.ndarray or jax.Array inputs only."
        )


def _target_jax_device():
    backend = jax.default_backend()
    if backend == "gpu":
        return jax.devices("gpu")[0]
    if backend == "tpu":
        return jax.devices("tpu")[0]
    return jax.devices("cpu")[0]


def stage_value(value: Any, *, allow_torch: bool = False):
    """Recursively stage *value* onto the active JAX device.

    Accepts numpy.ndarray and jax.Array inputs.  Torch tensors are rejected
    when *allow_torch* is False (default).  Use ``allow_torch=True`` only in
    legacy interop code paths (e.g. checkpoint conversion utilities).
    """
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value

    if isinstance(value, jax.Array):
        return value

    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            return value
        return jax.device_put(value, _target_jax_device())

    if isinstance(value, np.generic):
        return jax.device_put(np.asarray(value), _target_jax_device())

    if isinstance(value, Mapping):
        return {key: stage_value(item, allow_torch=allow_torch) for key, item in value.items()}

    if isinstance(value, tuple):
        return tuple(stage_value(item, allow_torch=allow_torch) for item in value)

    if isinstance(value, list):
        return [stage_value(item, allow_torch=allow_torch) for item in value]

    if _is_torch_tensor_like(value):
        if not allow_torch:
            raise TypeError(
                f"Unexpected torch.Tensor in JAX pipeline. "
                "Use allow_torch=True only in checkpoint conversion paths."
            )
        # Lazy torch interop: convert to numpy without importing torch at module level.
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()

    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            return value
        return jax.device_put(value, _target_jax_device())

    raise TypeError(f"Unsupported input type for staging: {type(value)}")


def stage_batch(batch: Any, *, allow_torch: bool = False):
    return stage_value(batch, allow_torch=allow_torch)


def iter_staged_batches(batches: Iterable[Any]) -> Iterator[Any]:
    for batch in batches:
        yield stage_batch(batch)
