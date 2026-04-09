# -*- coding: utf-8 -*-
"""Torch/JAX batch staging helpers for Gate 4 training."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def _is_torch_tensor_like(value: Any) -> bool:
    module_name = getattr(type(value), "__module__", "")
    return module_name == "torch" or module_name.startswith("torch.")


def _torch_device_type(value: Any) -> str | None:
    device = getattr(value, "device", None)
    return getattr(device, "type", None)


def _target_jax_device():
    backend = jax.default_backend()
    if backend == "gpu":
        return jax.devices("gpu")[0]
    if backend == "tpu":
        return jax.devices("tpu")[0]
    return jax.devices("cpu")[0]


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
    if contains_torch_tensors(value):
        raise TypeError(f"{context} contains torch.Tensor; Gate 4.5 JAX-native pipeline expects numpy.ndarray or jax.Array inputs")


def stage_value(value: Any, *, allow_torch: bool = True):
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

    if not allow_torch and _is_torch_tensor_like(value):
        raise TypeError("torch.Tensor is not allowed in this staging path")

    if hasattr(value, "detach"):
        value = value.detach()

    if hasattr(value, "is_contiguous") and callable(value.is_contiguous) and not value.is_contiguous():
        value = value.contiguous()

    # Torch CPU tensors should follow the normal device_put path so they land on
    # the active JAX device instead of staying committed on CPU via DLPack.
    if _is_torch_tensor_like(value) and _torch_device_type(value) == "cpu":
        value = value.cpu().numpy()

    if not isinstance(value, np.ndarray) and hasattr(value, "__dlpack__") and hasattr(value, "__dlpack_device__"):
        try:
            return jax.dlpack.from_dlpack(value)
        except (TypeError, ValueError, RuntimeError, BufferError):
            pass

    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()

    if isinstance(value, np.ndarray) and value.dtype.kind not in "biufc":
        return value

    return jax.device_put(value, _target_jax_device())


def stage_batch(batch: Any, *, allow_torch: bool = True):
    return stage_value(batch, allow_torch=allow_torch)


def iter_staged_batches(batches: Iterable[Any]) -> Iterator[Any]:
    for batch in batches:
        yield stage_batch(batch)
