# -*- coding: utf-8 -*-
"""Core JAX inference utilities for Gate 5."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from flax import nnx

from neuralwave_jax.architecture import create_jax_model_from_gin
from training.jax_bridge import stage_value
from training.jax_training import restore_model_checkpoint


def _as_jax_array(value: Any):
    return stage_value(value)


def _resolve_model_device(model):
    for leaf in jtu.tree_leaves(nnx.state(model)):
        candidate = getattr(leaf, "value", leaf)
        if isinstance(candidate, jax.Array):
            try:
                return next(iter(candidate.devices()))
            except (AttributeError, StopIteration, TypeError):
                continue

    backend = jax.default_backend()
    if backend == "gpu":
        return jax.devices("gpu")[0]
    if backend == "tpu":
        return jax.devices("tpu")[0]
    return jax.devices("cpu")[0]


def _array_on_reference_device(value: Any, reference: Any) -> jax.Array:
    array = _as_jax_array(value)
    if not isinstance(reference, jax.Array):
        return array
    try:
        target_device = next(iter(reference.devices()))
    except (AttributeError, StopIteration, TypeError):
        return array
    return jax.device_put(array, target_device)


def align_to_model_device(value: Any, model):
    target_device = _resolve_model_device(model)
    staged = stage_value(value)
    return jtu.tree_map(
        lambda leaf: jax.device_put(leaf, target_device) if isinstance(leaf, jax.Array) else leaf,
        staged,
    )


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


def _make_boundary_condition(target_step: jax.Array) -> jax.Array:
    boundary_condition = jnp.array(target_step, copy=True)
    return boundary_condition.at[:, 1:-1, 1:-1, :, :].set(0.0)


def _make_step_mask(mask: jax.Array, boundary_condition: jax.Array) -> jax.Array:
    step_mask = _squeeze_spatial_mask(mask)
    boundary_hits = jnp.sum(boundary_condition, axis=(-2, -1)) > 0
    return jnp.where(boundary_hits, False, step_mask)


def _prepare_input_norm(input_norm: Mapping[str, Any] | None):
    if input_norm is None:
        return None
    prepared = dict(input_norm)
    for key in ("scale", "min"):
        if key in prepared and prepared[key] is not None:
            prepared[key] = _as_jax_array(prepared[key])
    return prepared


def _leaf_transfer_nbytes(value: Any) -> tuple[int, int]:
    count = 0
    total_bytes = 0
    for leaf in jtu.tree_leaves(value):
        if isinstance(leaf, jax.Array):
            count += 1
            total_bytes += int(leaf.size) * np.dtype(leaf.dtype).itemsize
    return count, total_bytes


def device_to_host(value: Any, stats: dict[str, int] | None = None):
    count, total_bytes = _leaf_transfer_nbytes(value)
    if stats is not None:
        stats["host_transfer_count"] = stats.get("host_transfer_count", 0) + count
        stats["host_transfer_bytes"] = stats.get("host_transfer_bytes", 0) + total_bytes
    return jax.device_get(value)


def compute_wave_parameters_jax(
    spectra: Any,
    freq: Any,
    theta: Any,
    *,
    theta_in_degrees: bool = True,
) -> dict[str, jax.Array]:
    spectra = _as_jax_array(spectra)
    freq = _array_on_reference_device(freq, spectra).astype(jnp.float32)
    theta = _array_on_reference_device(theta, spectra).astype(jnp.float32)

    if theta_in_degrees:
        theta_rad = theta * jnp.pi / 180.0
        dtheta = jnp.abs(theta[1] - theta[0]) * jnp.pi / 180.0
    else:
        theta_rad = theta
        dtheta = jnp.abs(theta[1] - theta[0])

    df = jnp.diff(freq, prepend=freq[0:1])
    freq_b = freq.reshape((1,) * (spectra.ndim - 1) + (freq.shape[0],))
    theta_cos = jnp.cos(theta_rad).reshape((1,) * (spectra.ndim - 2) + (theta.shape[0], 1))
    theta_sin = jnp.sin(theta_rad).reshape((1,) * (spectra.ndim - 2) + (theta.shape[0], 1))
    df_b = df.reshape((1,) * (spectra.ndim - 1) + (df.shape[0],))

    weighted = spectra * df_b * dtheta
    m0 = jnp.sum(weighted, axis=(-2, -1))
    swh = 4.0 * jnp.sqrt(m0 + 1e-16)

    cf = jnp.sum(weighted * theta_cos, axis=(-2, -1))
    sf = jnp.sum(weighted * theta_sin, axis=(-2, -1))
    mwd = jnp.rad2deg(jnp.arctan2(sf + 1e-16, cf + 1e-16) + jnp.pi) % 360.0

    m_neg1 = jnp.sum(weighted * (freq_b ** -1), axis=(-2, -1))
    mwp = m_neg1 / (m0 + 1e-16)
    return {"swh": swh, "mwd": mwd, "mwp": mwp}


def _wavenumber_from_omega_jax(omega: Any, depth: Any, *, g: float = 9.81, iters: int = 20) -> jax.Array:
    omega = _as_jax_array(omega).astype(jnp.float32)
    depth = _as_jax_array(depth).astype(jnp.float32)
    omega_exp = omega.reshape((1,) * depth.ndim + omega.shape)
    depth_exp = depth[..., None]
    k = (omega_exp ** 2) / g
    for _ in range(iters):
        tanh_kd = jnp.tanh(k * depth_exp)
        f = g * k * tanh_kd - omega_exp ** 2
        df = g * tanh_kd + g * k * depth_exp * (1.0 - tanh_kd ** 2)
        k = k - f / (df + 1e-16)
    return k


def compute_stokes_drift_vector_jax(
    spectra: Any,
    freq: Any,
    theta: Any,
    depth: Any,
    *,
    g: float = 9.81,
    theta_in_degrees: bool = True,
) -> dict[str, jax.Array]:
    spectra = _as_jax_array(spectra)
    freq = _array_on_reference_device(freq, spectra).astype(jnp.float32)
    theta = _array_on_reference_device(theta, spectra).astype(jnp.float32)
    depth = _array_on_reference_device(depth, spectra).astype(jnp.float32)

    if theta_in_degrees:
        theta_rad = theta * jnp.pi / 180.0
        dtheta = jnp.abs(theta[1] - theta[0]) * jnp.pi / 180.0
    else:
        theta_rad = theta
        dtheta = jnp.abs(theta[1] - theta[0])

    df = jnp.diff(freq, prepend=freq[0:1])
    omega = 2.0 * jnp.pi * freq
    k = _wavenumber_from_omega_jax(omega, depth, g=g)

    omega_b = omega.reshape((1,) * depth.ndim + omega.shape)
    df_b = df.reshape((1,) * depth.ndim + df.shape)
    weight = (2.0 * g * k / (omega_b * jnp.tanh(2.0 * k * depth[..., None]) + 1e-16)) * k
    weight = weight * df_b * dtheta
    weight = weight[..., None, :]

    theta_cos = jnp.cos(theta_rad).reshape((1,) * (spectra.ndim - 2) + (theta.shape[0], 1))
    theta_sin = jnp.sin(theta_rad).reshape((1,) * (spectra.ndim - 2) + (theta.shape[0], 1))
    u_st = jnp.sum(spectra * weight * theta_cos, axis=(-2, -1))
    v_st = jnp.sum(spectra * weight * theta_sin, axis=(-2, -1))
    return {"stokes_u": u_st, "stokes_v": v_st}


def infer_single_step(
    model,
    spectra: jax.Array,
    forcing_step: jax.Array,
    bathy_step: jax.Array,
    target_step: jax.Array,
    mask: jax.Array,
    *,
    input_norm: Mapping[str, Any] | None = None,
):
    environments = _extract_env_step(forcing_step, bathy_step, input_norm)
    boundary_condition = _make_boundary_condition(target_step)
    step_mask = _make_step_mask(mask, boundary_condition)
    return model(
        spectra=spectra,
        environments=environments,
        mask=step_mask,
        boundary_condition=boundary_condition,
    )


infer_single_step_compiled = nnx.jit(infer_single_step)


@nnx.jit
def rollout_batch(
    model,
    spectra_init: jax.Array,
    forcings: jax.Array,
    bathy: jax.Array,
    targets: jax.Array,
    mask: jax.Array,
    *,
    input_norm: Mapping[str, Any] | None = None,
):
    spectra_next = jnp.squeeze(jnp.nan_to_num(spectra_init), axis=1)
    forcing_steps = jnp.swapaxes(forcings, 0, 1)
    bathy_steps = jnp.swapaxes(bathy, 0, 1)
    target_steps = jnp.swapaxes(jnp.nan_to_num(targets), 0, 1)

    def step_fn(carry, xs):
        forcing_step, bathy_step, target_step = xs
        spectra_step = infer_single_step(
            model,
            carry,
            forcing_step,
            bathy_step,
            target_step,
            mask,
            input_norm=input_norm,
        )
        return spectra_step, spectra_step

    _, rollout = jax.lax.scan(step_fn, spectra_next, (forcing_steps, bathy_steps, target_steps))
    return jnp.swapaxes(rollout, 0, 1)


def run_batch_inference(
    model,
    batch,
    *,
    freq: Any,
    theta_deg: Any,
    input_norm: Mapping[str, Any] | None = None,
    include_stokes: bool = False,
    export_predictions: bool = False,
    export_labels: bool = False,
    transfer_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    spec_ini, forcings, bathy, spec_label, mask, *_ = batch
    prepared_input_norm = align_to_model_device(_prepare_input_norm(input_norm), model)

    spec_ini = align_to_model_device(spec_ini, model)
    forcings = align_to_model_device(forcings, model)
    bathy = align_to_model_device(bathy, model)
    spec_label = align_to_model_device(spec_label, model)
    mask = align_to_model_device(mask, model)

    predictions = rollout_batch(
        model,
        spectra_init=spec_ini,
        forcings=forcings,
        bathy=bathy,
        targets=spec_label,
        mask=mask,
        input_norm=prepared_input_norm,
    )
    labels = jnp.nan_to_num(spec_label)
    pred_params = compute_wave_parameters_jax(predictions, freq, theta_deg, theta_in_degrees=True)
    label_params = compute_wave_parameters_jax(labels, freq, theta_deg, theta_in_degrees=True)
    if include_stokes:
        depth = bathy[..., 0] if bathy.ndim == 5 else bathy
        pred_params.update(compute_stokes_drift_vector_jax(predictions, freq, theta_deg, depth, theta_in_degrees=True))
        label_params.update(compute_stokes_drift_vector_jax(labels, freq, theta_deg, depth, theta_in_degrees=True))

    nan_present = jnp.any(jnp.isnan(predictions), axis=tuple(range(2, predictions.ndim)))
    result = {
        "predictions": device_to_host(predictions, transfer_stats) if export_predictions else predictions,
        "labels": device_to_host(labels, transfer_stats) if export_labels else labels,
        "pred_params": device_to_host(pred_params, transfer_stats),
        "label_params": device_to_host(label_params, transfer_stats),
        "stability": device_to_host((~nan_present).astype(jnp.uint8), transfer_stats),
    }
    return result


def create_inference_model(
    *,
    config_name: str,
    config_dir: str | Path | None,
    checkpoint_dir: str | Path | None,
    lon: Any,
    lat: Any,
    theta_deg: Any,
    freq: Any,
):
    model = create_jax_model_from_gin(config_name, config_dir)
    theta_rad = ((180.0 - np.asarray(theta_deg, dtype=np.float32)) % 360.0) * np.pi / 180.0
    model.set_wave_environment(
        lon=np.asarray(lon, dtype=np.float32),
        lat=np.asarray(lat, dtype=np.float32),
        theta=np.asarray(theta_rad, dtype=np.float32),
        freq=np.asarray(freq, dtype=np.float32),
    )
    if checkpoint_dir is not None:
        restore_model_checkpoint(model, checkpoint_dir)
    return model


__all__ = [
    "align_to_model_device",
    "compute_stokes_drift_vector_jax",
    "compute_wave_parameters_jax",
    "create_inference_model",
    "device_to_host",
    "infer_single_step",
    "infer_single_step_compiled",
    "rollout_batch",
    "run_batch_inference",
]