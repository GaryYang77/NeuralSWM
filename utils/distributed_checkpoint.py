# -*- coding: utf-8 -*-
"""Gate 6 distributed checkpoint helpers for NeuralWave JAX.

Wraps the existing Orbax-based checkpoint logic from
``training.jax_training`` to work in a multi-device SPMD environment:

* **Save** — gathers sharded model/optimizer state to host, then delegates
  to the existing ``save_checkpoint()`` (which uses ``ocp.PyTreeCheckpointer``).
* **Restore** — loads via the existing ``restore_checkpoint()`` /
  ``restore_model_checkpoint()``, then replicates parameters across the
  device mesh.

This module **does not modify** ``training/jax_training.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jax.sharding import Mesh

from training.jax_training import (
    restore_checkpoint,
    restore_model_checkpoint,
    save_checkpoint,
)
from utils.distributed import replicate_model


def save_distributed_checkpoint(
    model: Any,
    optimizer: Any,
    directory: str | Path,
    mesh: Mesh,
) -> Path:
    """Save a checkpoint from a distributed (possibly sharded) model.

    Parameters
    ----------
    model:
        Flax NNX model whose parameters may reside across multiple devices.
    optimizer:
        ``nnx.Optimizer`` with potentially sharded internal state.
    directory:
        Output directory for the Orbax checkpoint.
    mesh:
        The device mesh used during training.

    Returns
    -------
    Path
        The resolved checkpoint directory.

    Notes
    -----
    The existing ``save_checkpoint()`` already calls
    ``extract_host_training_state()`` which gathers everything to host via
    ``jax.device_get`` + ``np.asarray``.  This works correctly for both
    replicated and sharded arrays, so no extra gather step is needed here.
    """
    return save_checkpoint(model, optimizer, directory)


def restore_distributed_checkpoint(
    model: Any,
    optimizer: Any,
    directory: str | Path,
    mesh: Mesh,
) -> tuple[Any, Any]:
    """Restore a checkpoint and replicate state across *mesh*.

    Parameters
    ----------
    model:
        An uninitialised (or stale) NNX model to receive restored weights.
    optimizer:
        An ``nnx.Optimizer`` to receive restored optimizer state.
    directory:
        The Orbax checkpoint directory.
    mesh:
        The device mesh — restored parameters will be replicated across all
        devices in this mesh.

    Returns
    -------
    (model, optimizer)
        Both updated in-place with the restored and replicated state.
    """
    model, optimizer = restore_checkpoint(model, optimizer, directory)
    replicate_model(model, mesh)
    return model, optimizer


def restore_distributed_model_checkpoint(
    model: Any,
    directory: str | Path,
    mesh: Mesh,
) -> Any:
    """Restore model-only checkpoint and replicate across *mesh*.

    Analogous to :func:`restore_distributed_checkpoint` but for inference
    (no optimizer state).
    """
    model = restore_model_checkpoint(model, directory)
    replicate_model(model, mesh)
    return model
