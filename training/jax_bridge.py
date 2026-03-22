# -*- coding: utf-8 -*-
"""Torch/JAX batch staging helpers for Gate 4 training."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import jax
import jax.numpy as jnp


def stage_value(value: Any):
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value

    if isinstance(value, jax.Array):
        return value

    if isinstance(value, Mapping):
        return {key: stage_value(item) for key, item in value.items()}

    if isinstance(value, tuple):
        return tuple(stage_value(item) for item in value)

    if isinstance(value, list):
        return [stage_value(item) for item in value]

    if hasattr(value, "detach"):
        value = value.detach()

    if hasattr(value, "is_contiguous") and callable(value.is_contiguous) and not value.is_contiguous():
        value = value.contiguous()

    if hasattr(value, "__dlpack__") and hasattr(value, "__dlpack_device__"):
        try:
            return jax.dlpack.from_dlpack(value)
        except (TypeError, ValueError, RuntimeError, BufferError):
            pass

    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()

    return jnp.asarray(value)


def stage_batch(batch: Any):
    return stage_value(batch)


def iter_staged_batches(batches: Iterable[Any]) -> Iterator[Any]:
    for batch in batches:
        yield stage_batch(batch)
