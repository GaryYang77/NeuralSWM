# -*- coding: utf-8 -*-
"""JAX training infrastructure for NeuralSWM."""

from __future__ import annotations

import os
import random
import time
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from tqdm import tqdm

from dataloader_source_jax import ThreadPrefetcher
from training.jax_bridge import stage_batch, stage_value
from utils.distributed_padding import make_boundary_condition
from utils.logger import create_logger


MODEL_STATE_FILTERS = (nnx.Param, nnx.BatchStat)
logger = create_logger()


class _MappedIterable:
    """Apply a batch transform lazily while preserving ``len()`` when available."""

    def __init__(self, source: Iterable[Any], transform):
        self._source = source
        self._transform = transform

    def __len__(self):
        return len(self._source) if hasattr(self._source, "__len__") else 0

    def __iter__(self):
        for batch in self._source:
            yield self._transform(batch)


class _DevicePrefetchIterable:
    """Main-thread device prefetch queue for already host-prepared batches."""

    def __init__(self, source: Iterable[Any], buffer_size: int, transform):
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        self._source = source
        self._buffer_size = int(buffer_size)
        self._transform = transform

    def __len__(self):
        return len(self._source) if hasattr(self._source, "__len__") else 0

    def __iter__(self):
        source_iter = iter(self._source)
        queue: deque[Any] = deque()

        def enqueue(limit: int) -> None:
            for _ in range(limit):
                try:
                    batch = next(source_iter)
                except StopIteration:
                    return
                queue.append(self._transform(batch))

        enqueue(self._buffer_size)
        while queue:
            item = queue.popleft()
            yield item
            enqueue(1)

    def close(self) -> None:
        close = getattr(self._source, "close", None)
        if callable(close):
            close()


def _model_state(model):
    filtered_state = nnx.state(model, *MODEL_STATE_FILTERS)
    if isinstance(filtered_state, tuple):
        return nnx.merge_state(*filtered_state)
    return filtered_state


def set_global_seed(seed: int) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float
    weight_decay: float = 1e-5
    beta1: float = 0.9
    beta2: float = 0.99
    max_grad_norm: float = 1.0
    step_size: int = 20
    gamma: float = 0.5
    schedule_interval: str = "epoch"
    steps_per_epoch: int | None = None


def _as_jax_array(value: Any):
    return stage_value(value)


def _squeeze_spatial_mask(mask: Any) -> jax.Array:
    mask = _as_jax_array(mask)
    if mask.ndim == 5:
        mask = jnp.squeeze(mask, axis=-1)
        mask = jnp.squeeze(mask, axis=1)
    elif mask.ndim == 4:
        mask = jnp.squeeze(mask, axis=-1)
    if mask.ndim != 3:
        raise ValueError(f"Expected mask with 3/4/5 dims, got shape {mask.shape}")
    return mask.astype(bool)


def _prepare_spec_norm(spec_norm: Mapping[str, Any] | None):
    if spec_norm is None:
        return None

    mean = _as_jax_array(spec_norm.get("mean"))
    std = _as_jax_array(spec_norm.get("std"))
    if mean is None or std is None:
        raise ValueError("spec_norm must contain mean and std")
    if mean.shape != std.shape:
        raise ValueError(f"spec_norm mean/std shape mismatch: {mean.shape} vs {std.shape}")
    std = jnp.where(std == 0, jnp.ones_like(std), std)
    if mean.ndim == 1:
        return {
            "mean": mean.reshape(1, 1, 1, 1, 1, -1),
            "std": std.reshape(1, 1, 1, 1, 1, -1),
        }
    if mean.ndim == 3:
        return {
            "mean": mean.reshape(1, 1, mean.shape[0], mean.shape[1], 1, mean.shape[2]),
            "std": std.reshape(1, 1, std.shape[0], std.shape[1], 1, std.shape[2]),
        }
    raise ValueError(f"Unsupported spec_norm rank {mean.ndim}; expected 1D or 3D")


def _prepare_input_norm(input_norm: Mapping[str, Any] | None):
    if input_norm is None:
        return None
    prepared = dict(input_norm)
    for key in ("scale", "min"):
        if key in prepared and prepared[key] is not None:
            prepared[key] = _as_jax_array(prepared[key])
    return prepared


def _schedule_transition_steps(config: OptimizerConfig) -> int | None:
    if config.step_size <= 0:
        return None

    multiplier = 1
    if config.schedule_interval == "epoch":
        if not config.steps_per_epoch:
            raise ValueError("steps_per_epoch is required when schedule_interval='epoch'")
        multiplier = config.steps_per_epoch

    return config.step_size * multiplier


def create_optimizer(model, **kwargs: Any):
    config = OptimizerConfig(**kwargs)
    transition_steps = _schedule_transition_steps(config)
    if transition_steps is None:
        schedule = optax.constant_schedule(config.learning_rate)
    else:
        schedule = optax.exponential_decay(
            init_value=config.learning_rate,
            transition_steps=transition_steps,
            decay_rate=config.gamma,
            staircase=True,
        )
    tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.adamw(
            learning_rate=schedule,
            weight_decay=config.weight_decay,
            b1=config.beta1,
            b2=config.beta2,
        ),
    )
    optimizer = nnx.Optimizer(model, tx)
    return optimizer, schedule


def current_learning_rate(schedule, optimizer) -> float:
    step_value = jnp.maximum(optimizer.step.value - 1, 0)
    return float(jax.device_get(schedule(step_value)))


def validate_lead_time_loss_interval(lead_time_loss_interval: int) -> int:
    """Validate the rollout supervision interval.

    Parameters
    ----------
    lead_time_loss_interval : int
        Positive interval in rollout steps between two supervised endpoints.

    Returns
    -------
    int
        Validated positive interval.
    """
    interval = int(lead_time_loss_interval)
    if interval < 1:
        raise ValueError("lead_time_loss_interval must be >= 1")
    return interval


def supervised_rollout_steps(lead_time: int, lead_time_loss_interval: int) -> tuple[int, ...]:
    """Return 1-based rollout steps that contribute to the loss.

    Parameters
    ----------
    lead_time : int
        Total number of autoregressive rollout steps.
    lead_time_loss_interval : int
        Fixed supervision interval. The last rollout step is always included.

    Returns
    -------
    tuple[int, ...]
        Supervised rollout endpoints in 1-based indexing.
    """
    if lead_time < 1:
        raise ValueError("lead_time must be >= 1")

    interval = validate_lead_time_loss_interval(lead_time_loss_interval)
    full_chunk_count, tail_steps = divmod(int(lead_time), interval)
    endpoints = tuple(interval * (chunk_index + 1) for chunk_index in range(full_chunk_count))
    if tail_steps > 0 or not endpoints:
        endpoints = (*endpoints, int(lead_time))
    return endpoints


def supervised_rollout_count(lead_time: int, lead_time_loss_interval: int) -> int:
    """Return the number of rollout steps that contribute to the loss."""
    return len(supervised_rollout_steps(lead_time, lead_time_loss_interval))


def _extract_env_step(forcing_step: jax.Array, bathy_step: jax.Array, input_norm: Mapping[str, Any] | None):
    depth = bathy_step
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = jnp.squeeze(depth, axis=-1)
    environments = {
        "depth": depth,
        "bathymetry": forcing_step[:, :, :, 0],
        "wind_u": forcing_step[:, :, :, 1],
        "wind_v": forcing_step[:, :, :, 2],
    }
    if input_norm is not None:
        environments["input_norm"] = input_norm
    return environments

# TODO: If boundary is lat-periodic, remember to handle the wrap-around.
def _make_boundary_condition(
    target_step: jax.Array,
    original_spatial_shape: tuple[int, int] | None = None,
) -> jax.Array:
    return make_boundary_condition(
        target_step,
        original_spatial_shape=original_spatial_shape,
    )


def _make_step_mask(mask: jax.Array, boundary_condition: jax.Array) -> jax.Array:
    step_mask = _squeeze_spatial_mask(mask)
    boundary_hits = jnp.sum(boundary_condition, axis=(-2, -1)) > 0
    return jnp.where(boundary_hits, False, step_mask)


def _loss_mask(sparse_mask: jax.Array) -> jax.Array:
    return _squeeze_spatial_mask(sparse_mask)[:, None, ..., None, None]


def _significant_wave_height(spectra: jax.Array, freq: jax.Array, theta: jax.Array) -> jax.Array:
    """Match the established JAX inference spectrum-to-SWH convention."""
    df = jnp.diff(freq, prepend=freq[0:1])
    dtheta = jnp.abs(theta[1] - theta[0])
    df_b = df.reshape((1,) * (spectra.ndim - 1) + (df.shape[0],))
    m0 = jnp.sum(spectra * df_b * dtheta, axis=(-2, -1))
    return 4.0 * jnp.sqrt(m0 + 1e-16)


def _rollout_full_trajectory(step_fn, spectra_init: jax.Array, forcing_steps: jax.Array, bathy_steps: jax.Array, target_steps: jax.Array):
    _, rollout = jax.lax.scan(step_fn, spectra_init, (forcing_steps, bathy_steps, target_steps))
    return rollout, target_steps


def _rollout_supervised_chunks(
    step_fn,
    spectra_init: jax.Array,
    forcing_steps: jax.Array,
    bathy_steps: jax.Array,
    target_steps: jax.Array,
    *,
    lead_time_loss_interval: int,
):
    lead_time = int(target_steps.shape[0])
    interval = validate_lead_time_loss_interval(lead_time_loss_interval)
    full_chunk_count, tail_steps = divmod(lead_time, interval)
    carry = spectra_init
    supervised_predictions = None
    supervised_targets = None

    if full_chunk_count > 0:
        full_steps = full_chunk_count * interval
        full_forcing = forcing_steps[:full_steps].reshape((full_chunk_count, interval, *forcing_steps.shape[1:]))
        full_bathy = bathy_steps[:full_steps].reshape((full_chunk_count, interval, *bathy_steps.shape[1:]))
        full_targets = target_steps[:full_steps].reshape((full_chunk_count, interval, *target_steps.shape[1:]))

        # Roll out each interval-sized chunk in full, but only materialize the chunk endpoint.
        def chunk_fn(chunk_carry, xs):
            forcing_chunk, bathy_chunk, target_chunk = xs
            chunk_carry, _ = jax.lax.scan(step_fn, chunk_carry, (forcing_chunk, bathy_chunk, target_chunk))
            return chunk_carry, (chunk_carry, target_chunk[-1])

        carry, (supervised_predictions, supervised_targets) = jax.lax.scan(
            chunk_fn,
            carry,
            (full_forcing, full_bathy, full_targets),
        )

    if tail_steps > 0 or full_chunk_count == 0:
        tail_start = full_chunk_count * interval
        tail_forcing = forcing_steps[tail_start:]
        tail_bathy = bathy_steps[tail_start:]
        tail_targets = target_steps[tail_start:]
        carry, _ = jax.lax.scan(step_fn, carry, (tail_forcing, tail_bathy, tail_targets))
        tail_prediction = jnp.expand_dims(carry, axis=0)
        tail_target = jnp.expand_dims(tail_targets[-1], axis=0)
        if supervised_predictions is None:
            supervised_predictions = tail_prediction
            supervised_targets = tail_target
        else:
            supervised_predictions = jnp.concatenate((supervised_predictions, tail_prediction), axis=0)
            supervised_targets = jnp.concatenate((supervised_targets, tail_target), axis=0)

    return supervised_predictions, supervised_targets


def rollout_model(
    model,
    spectra_init: jax.Array,
    forcings: jax.Array,
    bathy: jax.Array,
    targets: jax.Array,
    mask: jax.Array,
    *,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
) -> tuple[jax.Array, jax.Array]:
    spectra_next = jnp.squeeze(jnp.nan_to_num(spectra_init), axis=1)
    targets = jnp.nan_to_num(targets)
    forcing_steps = jnp.swapaxes(forcings, 0, 1)
    bathy_steps = jnp.swapaxes(bathy, 0, 1)
    target_steps = jnp.swapaxes(targets, 0, 1)

    # scan returns (next_carry, y_t): here the same spectra_next feeds the next step and is also saved into the rollout trajectory.
    def step_fn(carry, xs):
        forcing_step, bathy_step, target_step = xs
        environments = _extract_env_step(forcing_step, bathy_step, input_norm)
        boundary_condition = _make_boundary_condition(
            target_step,
            original_spatial_shape=original_spatial_shape,
        )
        step_mask = _make_step_mask(mask, boundary_condition)
        spectra_next = model(
            spectra=carry,
            environments=environments,
            mask=step_mask,
            boundary_condition=boundary_condition,
        )
        return spectra_next, spectra_next

    interval = validate_lead_time_loss_interval(lead_time_loss_interval)
    if interval == 1:
        rollout, supervised_targets = _rollout_full_trajectory(step_fn, spectra_next, forcing_steps, bathy_steps, target_steps)
    else:
        rollout, supervised_targets = _rollout_supervised_chunks(
            step_fn,
            spectra_next,
            forcing_steps,
            bathy_steps,
            target_steps,
            lead_time_loss_interval=interval,
        )
    return jnp.swapaxes(rollout, 0, 1), jnp.swapaxes(supervised_targets, 0, 1)


def compute_loss(
    model,
    batch,
    *,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
    swh_weight: float = 0.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    spec_ini, forcings, bathy, targets, mask, sparse_mask, *rest = batch
    altimetry_swh = rest[0] if len(rest) == 2 else None
    altimetry_mask = rest[1] if len(rest) == 2 else None
    prepared_input_norm = _prepare_input_norm(input_norm)

    predictions, targets = rollout_model(
        model,
        spectra_init=spec_ini,
        forcings=forcings,
        bathy=bathy,
        targets=targets,
        mask=mask,
        lead_time_loss_interval=lead_time_loss_interval,
        input_norm=prepared_input_norm,
        original_spatial_shape=original_spatial_shape,
    )

    physical_predictions = predictions
    prepared_spec_norm = _prepare_spec_norm(spec_norm)
    if prepared_spec_norm is not None:
        predictions = (predictions - prepared_spec_norm["mean"]) / prepared_spec_norm["std"]
        targets = (targets - prepared_spec_norm["mean"]) / prepared_spec_norm["std"]

    mask_5d = _loss_mask(sparse_mask)
    squared_error = (predictions - targets) ** 2
    weighted_error = squared_error * mask_5d
    normalizer = jnp.maximum(jnp.sum(mask_5d) * predictions.shape[-2] * predictions.shape[-1], 1)
    spectrum_loss = jnp.sum(weighted_error) / normalizer

    altimetry_loss = jnp.asarray(0.0, dtype=spectrum_loss.dtype)
    altimetry_count = jnp.asarray(0.0, dtype=spectrum_loss.dtype)
    if altimetry_swh is not None:
        supervised_indices = np.asarray(
            supervised_rollout_steps(forcings.shape[1], lead_time_loss_interval),
            dtype=np.int32,
        ) - 1
        observed_swh = _as_jax_array(altimetry_swh)[:, supervised_indices]
        observed_mask = _as_jax_array(altimetry_mask)[:, supervised_indices].astype(bool)
        ocean_mask = _squeeze_spatial_mask(mask)[:, None, :, :]
        observed_mask = observed_mask & ocean_mask & jnp.isfinite(observed_swh)

        freq = jnp.ravel(model.metadata["freq"])
        theta = jnp.ravel(model.metadata["theta"])
        predicted_swh = _significant_wave_height(physical_predictions, freq, theta)
        error = predicted_swh - jnp.nan_to_num(observed_swh)
        abs_error = jnp.abs(error)
        huber = jnp.where(abs_error <= 1.0, 0.5 * error**2, abs_error - 0.5)
        altimetry_count = jnp.sum(observed_mask.astype(spectrum_loss.dtype))
        altimetry_loss = jnp.sum(jnp.where(observed_mask, huber, 0.0)) / jnp.maximum(altimetry_count, 1.0)

    loss = spectrum_loss + jnp.asarray(swh_weight, dtype=spectrum_loss.dtype) * altimetry_loss
    return loss, {
        "predictions": predictions,
        "targets": targets,
        "spectrum_loss": spectrum_loss,
        "altimetry_loss": altimetry_loss,
        "altimetry_count": altimetry_count,
    }


@nnx.jit(static_argnames=("lead_time_loss_interval",))
def train_step(
    model,
    optimizer,
    batch,
    *,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
    swh_weight: float = 0.0,
):
    def loss_fn(current_model):
        return compute_loss(
            current_model,
            batch,
            lead_time_loss_interval=lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=spec_norm,
            original_spatial_shape=original_spatial_shape,
            swh_weight=swh_weight,
        )

    (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    grad_norm = optax.tree.norm(grads)
    optimizer.update(grads)
    return {
        "loss": loss,
        "grad_norm": grad_norm,
        "predictions": aux["predictions"],
        "targets": aux["targets"],
        "spectrum_loss": aux["spectrum_loss"],
        "altimetry_loss": aux["altimetry_loss"],
        "altimetry_count": aux["altimetry_count"],
    }


@nnx.jit(static_argnames=("lead_time_loss_interval",))
def eval_step(
    model,
    batch,
    *,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
    swh_weight: float = 0.0,
):
    loss, aux = compute_loss(
        model,
        batch,
        lead_time_loss_interval=lead_time_loss_interval,
        input_norm=input_norm,
        spec_norm=spec_norm,
        original_spatial_shape=original_spatial_shape,
        swh_weight=swh_weight,
    )
    return {
        "loss": loss,
        "predictions": aux["predictions"],
        "targets": aux["targets"],
        "spectrum_loss": aux["spectrum_loss"],
        "altimetry_loss": aux["altimetry_loss"],
        "altimetry_count": aux["altimetry_count"],
    }


def _metric_to_float(value: Any) -> float:
    return float(jax.device_get(value))


def _training_batch(batch: Any):
    if isinstance(batch, (tuple, list)) and len(batch) >= 6:
        core = tuple(batch[:6])
        if len(batch) == 9:
            return core + (batch[7], batch[8])
        return core
    raise ValueError("Expected batch with at least 6 items: spec_ini, forcings, bathy, targets, mask, sparse_mask")


def _prepare_training_batch(batch: Any):
    return stage_batch(_training_batch(batch), allow_torch=False)


def _prefetched_batches(
    batches: Iterable[Any],
    *,
    buffer_size: int,
    transform,
):
    if buffer_size < 0:
        raise ValueError("device_prefetch_buffer must be >= 0")
    if buffer_size == 0:
        return _MappedIterable(batches, transform)
    return ThreadPrefetcher(batches, buffer_size=buffer_size, transform=transform)


def _device_buffered_batches(
    batches: Iterable[Any],
    *,
    host_buffer_size: int,
    device_buffer_size: int,
    host_transform,
    device_transform,
):
    if device_buffer_size < 0:
        raise ValueError("device_prefetch_buffer must be >= 0")

    host_prepared = _prefetched_batches(
        batches,
        buffer_size=host_buffer_size,
        transform=host_transform,
    )
    if device_buffer_size == 0:
        return _MappedIterable(host_prepared, device_transform)
    return _DevicePrefetchIterable(host_prepared, buffer_size=device_buffer_size, transform=device_transform)


def _close_prefetch_iterable(iterable: Any) -> None:
    close = getattr(iterable, "close", None)
    if callable(close):
        close()


def _batch_size(batch: Any) -> int:
    training_batch = _training_batch(batch)
    spec_ini = training_batch[0]
    shape = getattr(spec_ini, "shape", None)
    if shape is None or len(shape) == 0:
        raise ValueError("Unable to infer batch size from spec_ini")
    return int(shape[0])


def train_epoch(
    train_batches: Iterable[Any],
    model,
    optimizer,
    *,
    schedule=None,
    epoch_index: int | None = None,
    total_epochs: int | None = None,
    show_progress: bool = True,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
    device_prefetch_buffer: int = 2,
    swh_weight: float = 0.0,
):
    total_spectrum_loss = 0.0
    total_altimetry_loss = 0.0
    altimetry_count = 0.0
    total_grad_norm = 0.0
    num_batches = 0
    sample_count = 0

    prepared_batches = _prefetched_batches(
        train_batches,
        buffer_size=device_prefetch_buffer,
        transform=_prepare_training_batch,
    )
    progress = None
    iterable = prepared_batches
    if show_progress:
        total = len(prepared_batches) if hasattr(prepared_batches, "__len__") else None
        if epoch_index is not None and total_epochs is not None:
            desc = f"Epoch {epoch_index + 1}/{total_epochs} [Train]"
        else:
            desc = "Train"
        progress = tqdm(prepared_batches, desc=desc, total=total)
        iterable = progress

    try:
        for staged_batch in iterable:
            metrics = train_step(
                model,
                optimizer,
                staged_batch,
                lead_time_loss_interval=lead_time_loss_interval,
                input_norm=input_norm,
                spec_norm=spec_norm,
                original_spatial_shape=original_spatial_shape,
                swh_weight=swh_weight,
            )
            batch_loss = _metric_to_float(metrics["loss"])
            batch_spectrum_loss = _metric_to_float(metrics["spectrum_loss"])
            batch_altimetry_loss = _metric_to_float(metrics["altimetry_loss"])
            batch_altimetry_count = _metric_to_float(metrics["altimetry_count"])
            batch_grad_norm = _metric_to_float(metrics["grad_norm"])
            total_spectrum_loss += batch_spectrum_loss
            total_altimetry_loss += batch_altimetry_loss * batch_altimetry_count
            altimetry_count += batch_altimetry_count
            total_grad_norm += batch_grad_norm
            num_batches += 1
            sample_count += _batch_size(staged_batch)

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


def eval_epoch(
    val_batches: Iterable[Any],
    model,
    *,
    epoch_index: int | None = None,
    total_epochs: int | None = None,
    show_progress: bool = True,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
    device_prefetch_buffer: int = 2,
    swh_weight: float = 0.0,
):
    total_spectrum_loss = 0.0
    total_altimetry_loss = 0.0
    altimetry_count = 0.0
    num_batches = 0
    sample_count = 0

    prepared_batches = _prefetched_batches(
        val_batches,
        buffer_size=device_prefetch_buffer,
        transform=_prepare_training_batch,
    )
    progress = None
    iterable = prepared_batches
    if show_progress:
        total = len(prepared_batches) if hasattr(prepared_batches, "__len__") else None
        if epoch_index is not None and total_epochs is not None:
            desc = f"Epoch {epoch_index + 1}/{total_epochs} [Val]"
        else:
            desc = "Val"
        progress = tqdm(prepared_batches, desc=desc, total=total)
        iterable = progress

    try:
        for staged_batch in iterable:
            metrics = eval_step(
                model,
                staged_batch,
                lead_time_loss_interval=lead_time_loss_interval,
                input_norm=input_norm,
                spec_norm=spec_norm,
                original_spatial_shape=original_spatial_shape,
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
            sample_count += _batch_size(staged_batch)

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


def _state_to_host(state) -> Any:
    return nnx.to_pure_dict(
        state,
        extract_fn=lambda leaf: np.asarray(jax.device_get(leaf.value if hasattr(leaf, "value") else leaf)),
    )


def _restore_state(template_state, restored_state):
    nnx.replace_by_pure_dict(template_state, restored_state)
    return template_state


def extract_host_param_values(model) -> dict[str, Any]:
    return _state_to_host(nnx.state(model, nnx.Param))


def extract_host_training_state(model, optimizer) -> dict[str, Any]:
    return {
        "model_state": _state_to_host(_model_state(model)),
        "optimizer_state": _state_to_host(nnx.state(optimizer.opt_state)),
        "optimizer_step": np.asarray(jax.device_get(optimizer.step.value)),
    }


def save_checkpoint(model, optimizer, directory: str | Path) -> Path:
    directory = Path(directory).resolve()
    checkpoint = ocp.PyTreeCheckpointer()
    checkpoint.save(directory, extract_host_training_state(model, optimizer), force=True)
    return directory


def restore_checkpoint(model, optimizer, directory: str | Path):
    directory = Path(directory).resolve()
    checkpoint = ocp.PyTreeCheckpointer()
    restored = checkpoint.restore(directory)

    model_state = _restore_state(_model_state(model), restored["model_state"])
    optimizer_state = _restore_state(nnx.state(optimizer.opt_state), restored["optimizer_state"])
    nnx.update(model, model_state)
    nnx.update(optimizer.opt_state, optimizer_state)
    optimizer.step.value = jnp.asarray(restored["optimizer_step"])
    return model, optimizer


def restore_model_checkpoint(model, directory: str | Path):
    directory = Path(directory).resolve()
    checkpoint = ocp.PyTreeCheckpointer()
    restored = checkpoint.restore(directory)
    if "model_state" in restored:
        restored_state = restored["model_state"]
    else:
        restored_state = restored

    model_state = _restore_state(_model_state(model), restored_state)
    nnx.update(model, model_state)
    return model


def train_model(
    train_batches: Iterable[Any],
    val_batches: Iterable[Any],
    model,
    optimizer,
    schedule,
    *,
    epochs: int,
    patience: int | None = None,
    checkpoint_dir: str | Path | None = None,
    show_progress: bool = True,
    lead_time_loss_interval: int = 1,
    input_norm: Mapping[str, Any] | None = None,
    spec_norm: Mapping[str, Any] | None = None,
    eval_spec_norm: Mapping[str, Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
    device_prefetch_buffer: int = 2,
    swh_weight: float = 0.0,
):
    history = {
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

    logger.info("Starting JAX training loop (device_prefetch_buffer=%s)", device_prefetch_buffer)

    for epoch_index in range(epochs):
        train_start = time.perf_counter()
        train_metrics = train_epoch(
            train_batches,
            model,
            optimizer,
            schedule=schedule,
            epoch_index=epoch_index,
            total_epochs=epochs,
            show_progress=show_progress,
            lead_time_loss_interval=lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=spec_norm,
            original_spatial_shape=original_spatial_shape,
            device_prefetch_buffer=device_prefetch_buffer,
            swh_weight=swh_weight,
        )
        train_duration = time.perf_counter() - train_start

        val_start = time.perf_counter()
        val_metrics = eval_epoch(
            val_batches,
            model,
            epoch_index=epoch_index,
            total_epochs=epochs,
            show_progress=show_progress,
            lead_time_loss_interval=lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=eval_spec_norm,
            original_spatial_shape=original_spatial_shape,
            device_prefetch_buffer=device_prefetch_buffer,
            swh_weight=swh_weight,
        )
        val_duration = time.perf_counter() - val_start
        lr = current_learning_rate(schedule, optimizer)
        epoch_duration = train_duration + val_duration
        train_samples_per_sec = train_metrics["sample_count"] / max(train_duration, 1e-8)
        val_samples_per_sec = val_metrics["sample_count"] / max(val_duration, 1e-8)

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
            "Epoch %d/%d Summary: Train Loss=%.6f, Val Loss=%.6f, Grad Norm=%.6f, LR=%.1e, Train Time=%.2fs, Val Time=%.2fs",
            epoch_index + 1,
            epochs,
            train_metrics["loss"],
            val_metrics["loss"],
            train_metrics["grad_norm"],
            lr,
            train_duration,
            val_duration
        )

        if checkpoint_dir is not None and val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(model, optimizer, checkpoint_dir)
            stale_epochs = 0
            logger.info("Validation loss improved to %.6f. Best checkpoint saved to %s", best_val_loss, checkpoint_dir)
        else:
            stale_epochs += 1
            if patience is not None:
                logger.info("Validation loss did not improve. Early stopping counter: %d/%d", stale_epochs, patience)
            else:
                logger.info("Validation loss did not improve. Counter: %d", stale_epochs)

        if patience is not None and stale_epochs >= patience:
            logger.info("Early stopping triggered after %d stale epochs", stale_epochs)
            break

    logger.info("Training finished. Best validation loss: %.6f", best_val_loss)
    return history
