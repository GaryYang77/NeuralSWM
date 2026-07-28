# -*- coding: utf-8 -*-
"""Distributed training infrastructure for NeuralSWM JAX.

Wraps the existing single-device training loop from
``training.jax_training`` with SPMD-aware batch sharding.  The core
``train_step`` / ``eval_step`` / ``compute_loss`` functions remain
untouched — they are ``@nnx.jit``-decorated and XLA automatically
handles all-reduce through the sharding annotations on their inputs.

This module only adds:

1. Pre-step ``shard_batch()`` calls.
2. Distributed-aware checkpointing.
3. A ``distributed_train_model()`` entry point compatible with the
   ``train_model()`` signature.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping
from typing import Any

import jax
from jax.sharding import Mesh
from tqdm import tqdm

from training.jax_training import (
    _batch_size,
    _close_prefetch_iterable,
    _device_buffered_batches,
    _metric_to_float,
    _training_batch,
    current_learning_rate,
    eval_step,
    train_step,
)
from utils.distributed import apply_spatial_transform, shard_batch, spatial_plan_original_shape
from utils.distributed_checkpoint import save_distributed_checkpoint
from utils.logger import create_logger

logger = create_logger()


# ---------------------------------------------------------------------------
# Distributed epoch runners
# ---------------------------------------------------------------------------


def distributed_train_epoch(
    mesh: Mesh,
    batch_shardings: list[Any],
    train_batches: Iterable[Any],
    model: Any,
    optimizer: Any,
    *,
    schedule: Any = None,
    epoch_index: int | None = None,
    total_epochs: int | None = None,
    show_progress: bool = True,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    spatial_plan: Any = None,
    device_prefetch_buffer: int = 2,
    swh_weight: float = 0.0,
) -> dict[str, Any]:
    """Run one training epoch with SPMD batch sharding.

    Identical to ``jax_training.train_epoch()`` except that each batch
    is sharded across the device mesh before being passed to ``train_step``.
    """
    total_spectrum_loss = 0.0
    total_altimetry_loss = 0.0
    altimetry_count = 0.0
    total_grad_norm = 0.0
    num_batches = 0
    sample_count = 0

    def prepare_host_batch(batch: Any):
        prepared = _training_batch(batch)
        if spatial_plan is not None:
            prepared = apply_spatial_transform(prepared, spatial_plan)
        return prepared

    prepared_batches = _device_buffered_batches(
        train_batches,
        host_buffer_size=device_prefetch_buffer,
        device_buffer_size=device_prefetch_buffer,
        host_transform=prepare_host_batch,
        device_transform=lambda batch: shard_batch(batch, batch_shardings),
    )
    progress = None
    iterable = prepared_batches
    if show_progress:
        total = len(prepared_batches) if hasattr(prepared_batches, "__len__") else None
        if epoch_index is not None and total_epochs is not None:
            desc = f"Epoch {epoch_index + 1}/{total_epochs} [DistTrain]"
        else:
            desc = "DistTrain"
        progress = tqdm(prepared_batches, desc=desc, total=total)
        iterable = progress

    try:
        for sharded in iterable:
            metrics = train_step(
                model, optimizer, sharded,
                lead_time_loss_interval=lead_time_loss_interval,
                input_norm=input_norm, spec_norm=spec_norm,
                original_spatial_shape=spatial_plan_original_shape(spatial_plan),
                swh_weight=swh_weight,
            )
            batch_loss = _metric_to_float(metrics["loss"])
            batch_grad_norm = _metric_to_float(metrics["grad_norm"])
            batch_spectrum_loss = _metric_to_float(metrics["spectrum_loss"])
            batch_altimetry_loss = _metric_to_float(metrics["altimetry_loss"])
            batch_altimetry_count = _metric_to_float(metrics["altimetry_count"])
            total_spectrum_loss += batch_spectrum_loss
            total_altimetry_loss += batch_altimetry_loss * batch_altimetry_count
            altimetry_count += batch_altimetry_count
            total_grad_norm += batch_grad_norm
            num_batches += 1
            sample_count += _batch_size(sharded)

            if show_progress:
                postfix = {
                    "loss": f"{batch_loss:.6f}",
                    "grad": f"{batch_grad_norm:.3f}",
                }
                if schedule is not None:
                    postfix["lr"] = f"{current_learning_rate(schedule, optimizer):.1e}"
                iterable.set_postfix(postfix)
    finally:
        if progress is not None:
            progress.close()
        _close_prefetch_iterable(prepared_batches)

    if num_batches == 0:
        raise ValueError("train_batches is empty")

    spectrum_loss = total_spectrum_loss / num_batches
    altimetry_loss = total_altimetry_loss / altimetry_count if altimetry_count else 0.0
    return {
        "loss": spectrum_loss + swh_weight * altimetry_loss,
        "spectrum_loss": spectrum_loss,
        "altimetry_loss": altimetry_loss,
        "altimetry_count": int(altimetry_count),
        "grad_norm": total_grad_norm / num_batches,
        "sample_count": sample_count,
        "num_batches": num_batches,
    }


def distributed_eval_epoch(
    mesh: Mesh,
    batch_shardings: list[Any],
    val_batches: Iterable[Any],
    model: Any,
    *,
    epoch_index: int | None = None,
    total_epochs: int | None = None,
    show_progress: bool = True,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    spatial_plan: Any = None,
    device_prefetch_buffer: int = 2,
    swh_weight: float = 0.0,
) -> dict[str, Any]:
    """Run one validation epoch with SPMD batch sharding."""
    total_spectrum_loss = 0.0
    total_altimetry_loss = 0.0
    altimetry_count = 0.0
    num_batches = 0
    sample_count = 0

    def prepare_host_batch(batch: Any):
        prepared = _training_batch(batch)
        if spatial_plan is not None:
            prepared = apply_spatial_transform(prepared, spatial_plan)
        return prepared

    prepared_batches = _device_buffered_batches(
        val_batches,
        host_buffer_size=device_prefetch_buffer,
        device_buffer_size=device_prefetch_buffer,
        host_transform=prepare_host_batch,
        device_transform=lambda batch: shard_batch(batch, batch_shardings),
    )
    progress = None
    iterable = prepared_batches
    if show_progress:
        total = len(prepared_batches) if hasattr(prepared_batches, "__len__") else None
        if epoch_index is not None and total_epochs is not None:
            desc = f"Epoch {epoch_index + 1}/{total_epochs} [DistVal]"
        else:
            desc = "DistVal"
        progress = tqdm(prepared_batches, desc=desc, total=total)
        iterable = progress

    try:
        for sharded in iterable:
            metrics = eval_step(
                model, sharded,
                lead_time_loss_interval=lead_time_loss_interval,
                input_norm=input_norm, spec_norm=spec_norm,
                original_spatial_shape=spatial_plan_original_shape(spatial_plan),
                swh_weight=swh_weight,
            )
            batch_loss = _metric_to_float(metrics["loss"])
            batch_spectrum_loss = _metric_to_float(metrics["spectrum_loss"])
            batch_altimetry_loss = _metric_to_float(metrics["altimetry_loss"])
            batch_altimetry_count = _metric_to_float(metrics["altimetry_count"])
            total_spectrum_loss += batch_spectrum_loss
            total_altimetry_loss += batch_altimetry_loss * batch_altimetry_count
            altimetry_count += batch_altimetry_count
            num_batches += 1
            sample_count += _batch_size(sharded)

            if show_progress:
                iterable.set_postfix({"loss": f"{batch_loss:.6f}"})
    finally:
        if progress is not None:
            progress.close()
        _close_prefetch_iterable(prepared_batches)

    if num_batches == 0:
        raise ValueError("val_batches is empty")

    spectrum_loss = total_spectrum_loss / num_batches
    altimetry_loss = total_altimetry_loss / altimetry_count if altimetry_count else 0.0
    return {
        "loss": spectrum_loss + swh_weight * altimetry_loss,
        "spectrum_loss": spectrum_loss,
        "altimetry_loss": altimetry_loss,
        "altimetry_count": int(altimetry_count),
        "sample_count": sample_count,
        "num_batches": num_batches,
    }


# ---------------------------------------------------------------------------
# Full distributed training loop
# ---------------------------------------------------------------------------


def distributed_train_model(
    mesh: Mesh,
    batch_shardings: list[Any],
    train_batches: Iterable[Any],
    val_batches: Iterable[Any],
    model: Any,
    optimizer: Any,
    schedule: Any,
    *,
    epochs: int,
    patience: int | None = None,
    checkpoint_dir: str | None = None,
    show_progress: bool = True,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    eval_spec_norm: Mapping[str, Any] | None = None,
    spatial_plan: Any = None,
    device_prefetch_buffer: int = 2,
    swh_weight: float = 0.0,
) -> dict[str, list[Any]]:
    """Distributed version of ``training.jax_training.train_model()``.

    The training loop structure is intentionally identical — only two
    differences:

    1. Each batch is sharded before entering ``train_step`` / ``eval_step``.
    2. Checkpoints use ``save_distributed_checkpoint()`` which gathers
       sharded state back to host before writing.
    """
    history: dict[str, list[Any]] = {
        "train_loss": [],
        "val_loss": [],
        "grad_norm": [],
        "learning_rate": [],
        "train_epoch_time_sec": [],
        "val_epoch_time_sec": [],
        "epoch_time_sec": [],
        "train_samples_per_sec": [],
        "val_samples_per_sec": [],
        "train_spectrum_loss": [],
        "val_spectrum_loss": [],
        "train_altimetry_huber": [],
        "val_altimetry_huber": [],
        "train_altimetry_count": [],
        "val_altimetry_count": [],
    }
    best_val_loss = float("inf")
    stale_epochs = 0

    logger.info(
        "Starting distributed JAX training loop (mesh=%s, axes=%s, device_prefetch_buffer=%s)",
        mesh.shape, mesh.axis_names, device_prefetch_buffer,
    )

    for epoch_index in range(epochs):
        # -- Train --
        train_start = time.perf_counter()
        train_metrics = distributed_train_epoch(
            mesh, batch_shardings, train_batches, model, optimizer,
            schedule=schedule,
            epoch_index=epoch_index,
            total_epochs=epochs,
            show_progress=show_progress,
            lead_time_loss_interval=lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=spec_norm,
            spatial_plan=spatial_plan,
            device_prefetch_buffer=device_prefetch_buffer,
            swh_weight=swh_weight,
        )
        train_duration = time.perf_counter() - train_start

        # -- Validate --
        val_start = time.perf_counter()
        val_metrics = distributed_eval_epoch(
            mesh, batch_shardings, val_batches, model,
            epoch_index=epoch_index,
            total_epochs=epochs,
            show_progress=show_progress,
            lead_time_loss_interval=lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=eval_spec_norm,
            spatial_plan=spatial_plan,
            device_prefetch_buffer=device_prefetch_buffer,
            swh_weight=swh_weight,
        )
        val_duration = time.perf_counter() - val_start

        lr = current_learning_rate(schedule, optimizer)
        epoch_duration = train_duration + val_duration
        train_sps = train_metrics["sample_count"] / max(train_duration, 1e-8)
        val_sps = val_metrics["sample_count"] / max(val_duration, 1e-8)

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_spectrum_loss"].append(train_metrics["spectrum_loss"])
        history["val_spectrum_loss"].append(val_metrics["spectrum_loss"])
        history["train_altimetry_huber"].append(train_metrics["altimetry_loss"])
        history["val_altimetry_huber"].append(val_metrics["altimetry_loss"])
        history["train_altimetry_count"].append(train_metrics["altimetry_count"])
        history["val_altimetry_count"].append(val_metrics["altimetry_count"])
        history["grad_norm"].append(train_metrics["grad_norm"])
        history["learning_rate"].append(lr)
        history["train_epoch_time_sec"].append(train_duration)
        history["val_epoch_time_sec"].append(val_duration)
        history["epoch_time_sec"].append(epoch_duration)

        logger.info(
            "Epoch %d/%d Summary: Train Loss=%.6f, Val Loss=%.6f, "
            "Grad Norm=%.6f, LR=%.1e, Train=%.2fs, Val=%.2fs",
            epoch_index + 1, epochs,
            train_metrics["loss"], val_metrics["loss"],
            train_metrics["grad_norm"], lr,
            train_duration, val_duration,
        )

        # -- Checkpoint --
        if checkpoint_dir is not None and val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_distributed_checkpoint(model, optimizer, checkpoint_dir, mesh)
            stale_epochs = 0
            logger.info(
                "Validation loss improved to %.6f. Checkpoint saved to %s",
                best_val_loss, checkpoint_dir,
            )
        else:
            stale_epochs += 1
            if patience is not None:
                logger.info(
                    "Validation loss did not improve. Early stopping: %d/%d",
                    stale_epochs, patience,
                )
            else:
                logger.info(
                    "Validation loss did not improve. Counter: %d",
                    stale_epochs,
                )

        if patience is not None and stale_epochs >= patience:
            logger.info("Early stopping triggered after %d stale epochs", stale_epochs)
            break

    logger.info("Distributed training finished. Best val loss: %.6f", best_val_loss)
    return history
