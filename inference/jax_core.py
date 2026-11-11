# -*- coding: utf-8 -*-
"""Core JAX inference utilities for NeuralSWM."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec

from neuralwave_jax.architecture import create_jax_model_from_gin
from training.jax_bridge import stage_value
from utils.distributed_padding import make_boundary_condition
from training.jax_training import restore_model_checkpoint
from weight_portability import (
    UNET_PARAMETERIZATION_C5_MAPPING,
    load_jax_npz,
    load_torch_state_dict,
    strip_torch_compile_prefix,
    torch_state_dict_to_jax_tree,
)


def _as_jax_array(value: Any):
    return stage_value(value)


def _merged_model_state(module):
    state = nnx.state(module, nnx.Param, nnx.BatchStat)
    if isinstance(state, tuple):
        return nnx.merge_state(*state)
    return state


def _set_inference_mode(model) -> None:
    parameterization = getattr(model, "parameterization", None)
    if parameterization is not None and hasattr(parameterization, "use_running_average"):
        parameterization.use_running_average = True


def _extract_unet_parameterization_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    normalized = strip_torch_compile_prefix(state_dict)
    candidates = (
        "parameterization.",
        "",
    )
    for prefix in candidates:
        unet_state = {
            key[len(prefix) :]: value
            for key, value in normalized.items()
            if key.startswith(f"{prefix}unet.")
        }
        if unet_state:
            return unet_state
    raise ValueError("Torch checkpoint does not contain parameterization.unet / unet weights")


def _install_parameterization_tree(model, jax_tree: Mapping[str, Any]):
    state = _merged_model_state(model.parameterization)
    nnx.replace_by_pure_dict(state, jtu.tree_map(jnp.asarray, jax_tree))
    nnx.update(model.parameterization, state)
    _set_inference_mode(model)
    return model


def _restore_torch_unet_checkpoint(model, checkpoint_path: str | Path):
    try:
        torch_state = load_torch_state_dict(checkpoint_path)
    except ImportError as exc:
        raise ImportError(
            "Torch is required to read PyTorch .pt/.pth checkpoints because they are serialized "
            "with torch.save (pickle + Torch storages). Convert this checkpoint once in an "
            "environment with Torch, then run JAX-only inference from the exported .npz:\n"
            f"  python scripts/convert_torch_unet_checkpoint_to_jax_npz.py --checkpoint {checkpoint_path} "
            "--output /path/to/model_unetParam_c5_weights.npz"
        ) from exc
    unet_state = _extract_unet_parameterization_state_dict(torch_state)
    jax_tree = torch_state_dict_to_jax_tree(unet_state, UNET_PARAMETERIZATION_C5_MAPPING)
    return _install_parameterization_tree(model, jax_tree)


def _restore_jax_npz_parameterization(model, checkpoint_path: str | Path):
    jax_tree = load_jax_npz(checkpoint_path)
    return _install_parameterization_tree(model, jax_tree)


def _restore_inference_checkpoint(model, checkpoint_dir: str | Path | None):
    if checkpoint_dir is None:
        _set_inference_mode(model)
        return model

    checkpoint_path = Path(checkpoint_dir)
    if checkpoint_path.is_file() and checkpoint_path.suffix.lower() in {".pt", ".pth"}:
        return _restore_torch_unet_checkpoint(model, checkpoint_path)
    if checkpoint_path.is_file() and checkpoint_path.suffix.lower() == ".npz":
        return _restore_jax_npz_parameterization(model, checkpoint_path)

    restore_model_checkpoint(model, checkpoint_path)
    _set_inference_mode(model)
    return model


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
    sharding = getattr(reference, "sharding", None)
    if isinstance(sharding, NamedSharding):
        replicated = NamedSharding(sharding.mesh, PartitionSpec())
        return jax.device_put(array, replicated)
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


def _export_result(value: Any, *, export_to_host: bool, stats: dict[str, int] | None = None):
    if value is None:
        return None
    if export_to_host:
        return device_to_host(value, stats)
    return None


def _stack_step_outputs(step_outputs: list[dict[str, jax.Array]]) -> dict[str, jax.Array] | None:
    if not step_outputs:
        return None
    return jtu.tree_map(lambda *leaves: jnp.stack(leaves, axis=1), *step_outputs)


def _rollout_param_outputs_stepwise(
    model,
    spec_ini: jax.Array,
    forcings: jax.Array,
    bathy: jax.Array,
    spec_label: jax.Array,
    mask: jax.Array,
    *,
    freq: Any,
    theta_deg: Any,
    input_norm: Mapping[str, Any] | None = None,
    include_stokes: bool = False,
    export_stability: bool = False,
    original_spatial_shape: tuple[int, int] | None = None,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array | None]:
    spectra_next = jnp.squeeze(jnp.nan_to_num(spec_ini), axis=1)
    pred_param_steps: list[dict[str, jax.Array]] = []
    label_param_steps: list[dict[str, jax.Array]] = []
    stability_steps: list[jax.Array] = []

    for step in range(forcings.shape[1]):
        forcing_step = forcings[:, step]
        bathy_step = bathy[:, step]
        target_step = jnp.nan_to_num(spec_label[:, step])
        spectra_next = infer_single_step_compiled(
            model,
            spectra_next,
            forcing_step,
            bathy_step,
            target_step,
            mask,
            input_norm=input_norm,
            original_spatial_shape=original_spatial_shape,
        )

        pred_params = compute_wave_parameters_jax(spectra_next, freq, theta_deg, theta_in_degrees=True)
        label_params = compute_wave_parameters_jax(target_step, freq, theta_deg, theta_in_degrees=True)
        if include_stokes:
            pred_params.update(compute_stokes_drift_vector_jax(spectra_next, freq, theta_deg, bathy_step, theta_in_degrees=True))
            label_params.update(compute_stokes_drift_vector_jax(target_step, freq, theta_deg, bathy_step, theta_in_degrees=True))

        pred_param_steps.append(pred_params)
        label_param_steps.append(label_params)
        if export_stability:
            stability_steps.append((~jnp.any(jnp.isnan(spectra_next), axis=tuple(range(1, spectra_next.ndim)))).astype(jnp.uint8))

    pred_params = _stack_step_outputs(pred_param_steps)
    label_params = _stack_step_outputs(label_param_steps)
    stability = jnp.stack(stability_steps, axis=1) if stability_steps else None
    return pred_params, label_params, stability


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
    return _compute_wave_parameters_from_device_arrays(
        spectra,
        freq,
        theta,
        theta_in_degrees=theta_in_degrees,
    )


def _compute_wave_parameters_from_device_arrays(
    spectra: jax.Array,
    freq: jax.Array,
    theta: jax.Array,
    *,
    theta_in_degrees: bool = True,
) -> dict[str, jax.Array]:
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


@partial(jax.jit, static_argnames=("theta_in_degrees",))
def _compute_wave_parameters_pair_and_nan_compiled(
    pred_spectra: jax.Array,
    label_spectra: jax.Array,
    freq: jax.Array,
    theta: jax.Array,
    *,
    theta_in_degrees: bool = True,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    pred_params = _compute_wave_parameters_from_device_arrays(
        pred_spectra,
        freq,
        theta,
        theta_in_degrees=theta_in_degrees,
    )
    label_params = _compute_wave_parameters_from_device_arrays(
        label_spectra,
        freq,
        theta,
        theta_in_degrees=theta_in_degrees,
    )
    has_nan = jnp.any(jnp.isnan(pred_spectra))
    return pred_params, label_params, has_nan


def compute_wave_parameters_pair_and_nan_jax(
    pred_spectra: Any,
    label_spectra: Any,
    freq: Any,
    theta: Any,
    *,
    theta_in_degrees: bool = True,
) -> tuple[dict[str, jax.Array], dict[str, jax.Array], jax.Array]:
    """Compute prediction/label wave parameters and NaN status in one JIT graph."""
    pred_spectra = _as_jax_array(pred_spectra)
    label_spectra = _as_jax_array(label_spectra)
    freq = _array_on_reference_device(freq, pred_spectra).astype(jnp.float32)
    theta = _array_on_reference_device(theta, pred_spectra).astype(jnp.float32)
    return _compute_wave_parameters_pair_and_nan_compiled(
        pred_spectra,
        label_spectra,
        freq,
        theta,
        theta_in_degrees=theta_in_degrees,
    )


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


# ---------------------------------------------------------------------------
#  Stokes drift weight cache (mirrors Torch _precompute_stokes_weights)
# ---------------------------------------------------------------------------

class StokesCache(NamedTuple):
    """Pre-computed Stokes drift weights (NumPy arrays, host-side).

    Created once at the start of E2E inference to avoid repeating the
    expensive Newton iteration for wavenumber every step.
    """
    weight_full: np.ndarray   # [1, W, H, 1, F]
    cos_term: np.ndarray      # [1, 1, 1, D, 1]
    sin_term: np.ndarray      # [1, 1, 1, D, 1]


def _wavenumber_from_omega_np(
    omega: np.ndarray,
    depth: np.ndarray,
    *,
    g: float = 9.81,
    iters: int = 50,
) -> np.ndarray:
    """Newton iteration for wavenumber (NumPy, host-side, executed once)."""
    omega_exp = omega.reshape((1,) * depth.ndim + omega.shape)
    depth_exp = depth[..., np.newaxis]
    k = (omega_exp ** 2) / g
    for _ in range(iters):
        tanh_kd = np.tanh(k * depth_exp)
        f = g * k * tanh_kd - omega_exp ** 2
        df = g * tanh_kd + g * k * depth_exp * (1.0 - tanh_kd ** 2)
        k = k - f / (df + 1e-16)
    return k


def precompute_stokes_weights(
    freq: np.ndarray,
    theta_deg: np.ndarray,
    depth_2d: np.ndarray,
    *,
    g: float = 9.81,
) -> StokesCache:
    """Pre-compute Stokes drift integration weights.

    Performs the full Newton iteration for wavenumber **once** so that each
    E2E step only needs a cheap matrix multiply via ``fast_stokes_drift``.

    Parameters
    ----------
    freq : (F,) float32
    theta_deg : (D,) float32  in degrees
    depth_2d : (W, H) float32  bathymetry (positive = ocean depth)
    g : gravity constant

    Returns
    -------
    StokesCache
    """
    freq = np.asarray(freq, dtype=np.float32)
    theta_deg = np.asarray(theta_deg, dtype=np.float32)
    depth_2d = np.asarray(depth_2d, dtype=np.float32)

    theta_rad = np.deg2rad(theta_deg)
    dtheta = float(np.abs(theta_rad[1] - theta_rad[0]))
    df = np.diff(freq, prepend=freq[0:1])
    omega = 2.0 * np.pi * freq  # (F,)

    # Newton solve on (W, H) depth grid → k shape (W, H, F)
    k = _wavenumber_from_omega_np(omega, depth_2d, g=g, iters=50)

    # weight_full: (1, W, H, 1, F)
    depth_exp = depth_2d[..., np.newaxis]                     # (W, H, 1)
    omega_b = omega.reshape((1,) * depth_2d.ndim + omega.shape)  # (1, 1, F)
    df_b = df.reshape((1,) * depth_2d.ndim + df.shape)           # (1, 1, F)
    denominator = omega_b * np.tanh(2.0 * k * depth_exp) + 1e-16
    weight_full = (2.0 * g * k / denominator) * k * df_b * dtheta
    weight_full = weight_full[np.newaxis, :, :, np.newaxis, :]   # (1, W, H, 1, F)

    cos_term = np.cos(theta_rad).reshape(1, 1, 1, -1, 1).astype(np.float32)
    sin_term = np.sin(theta_rad).reshape(1, 1, 1, -1, 1).astype(np.float32)

    return StokesCache(weight_full=weight_full, cos_term=cos_term, sin_term=sin_term)


def fast_stokes_drift(
    spectra_np: np.ndarray,
    cache: StokesCache,
) -> dict[str, np.ndarray]:
    """Fast per-step Stokes drift using cached weights (no Newton iteration).

    Parameters
    ----------
    spectra_np : (1, W, H, D, F) float32  host-side NumPy array
    cache : StokesCache from ``precompute_stokes_weights``

    Returns
    -------
    dict with ``stokes_u`` and ``stokes_v``, each (1, W, H).
    """
    u_st = np.sum(spectra_np * cache.weight_full * cache.cos_term, axis=(-2, -1))
    v_st = np.sum(spectra_np * cache.weight_full * cache.sin_term, axis=(-2, -1))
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
    original_spatial_shape: tuple[int, int] | None = None,
):
    environments = _extract_env_step(forcing_step, bathy_step, input_norm)
    boundary_condition = _make_boundary_condition(
        target_step,
        original_spatial_shape=original_spatial_shape,
    )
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
    original_spatial_shape: tuple[int, int] | None = None,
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
            original_spatial_shape=original_spatial_shape,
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
    export_param_outputs: bool | None = None,
    export_stability: bool | None = None,
    transfer_stats: dict[str, int] | None = None,
    batch_shardings: list[Any] | None = None,
    original_spatial_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    spec_ini, forcings, bathy, spec_label, mask, *_ = batch
    prepared_input_norm = _prepare_input_norm(input_norm)

    if export_param_outputs is None:
        export_param_outputs = export_predictions or export_labels
    if export_stability is None:
        export_stability = export_predictions or export_labels

    use_stepwise_param_export = export_param_outputs and not export_predictions and not export_labels

    if batch_shardings is not None:
        # Distributed path: stage → shard across mesh
        from training.jax_bridge import stage_batch
        from utils.distributed import shard_batch
        staged = stage_batch((spec_ini, forcings, bathy, spec_label, mask), allow_torch=False)
        spec_ini, forcings, bathy, spec_label, mask = shard_batch(staged, batch_shardings)
        prepared_input_norm = stage_value(prepared_input_norm)
    else:
        # Single-device path
        prepared_input_norm = align_to_model_device(prepared_input_norm, model)
        spec_ini = align_to_model_device(spec_ini, model)
        forcings = align_to_model_device(forcings, model)
        bathy = align_to_model_device(bathy, model)
        spec_label = align_to_model_device(spec_label, model)
        mask = align_to_model_device(mask, model)

    predictions = None
    labels = None
    pred_params = None
    label_params = None
    stability = None
    if use_stepwise_param_export:
        pred_params, label_params, stability = _rollout_param_outputs_stepwise(
            model,
            spec_ini,
            forcings,
            bathy,
            spec_label,
            mask,
            freq=freq,
            theta_deg=theta_deg,
            input_norm=prepared_input_norm,
            include_stokes=include_stokes,
            export_stability=export_stability,
            original_spatial_shape=original_spatial_shape,
        )
    else:
        predictions = rollout_batch(
            model,
            spectra_init=spec_ini,
            forcings=forcings,
            bathy=bathy,
            targets=spec_label,
            mask=mask,
            input_norm=prepared_input_norm,
            original_spatial_shape=original_spatial_shape,
        )
        labels = jnp.nan_to_num(spec_label) if (export_labels or export_param_outputs) else None
        if export_param_outputs:
            pred_params = compute_wave_parameters_jax(predictions, freq, theta_deg, theta_in_degrees=True)
            label_params = compute_wave_parameters_jax(labels, freq, theta_deg, theta_in_degrees=True)
            if include_stokes:
                depth = bathy[..., 0] if bathy.ndim == 5 else bathy
                pred_params.update(compute_stokes_drift_vector_jax(predictions, freq, theta_deg, depth, theta_in_degrees=True))
                label_params.update(compute_stokes_drift_vector_jax(labels, freq, theta_deg, depth, theta_in_degrees=True))

        if export_stability:
            nan_present = jnp.any(jnp.isnan(predictions), axis=tuple(range(2, predictions.ndim)))
            stability = (~nan_present).astype(jnp.uint8)

    result = {
        "predictions": _export_result(predictions, export_to_host=export_predictions, stats=transfer_stats),
        "labels": _export_result(labels, export_to_host=export_labels, stats=transfer_stats),
        "pred_params": _export_result(pred_params, export_to_host=export_param_outputs, stats=transfer_stats),
        "label_params": _export_result(label_params, export_to_host=export_param_outputs, stats=transfer_stats),
        "stability": _export_result(stability, export_to_host=export_stability, stats=transfer_stats),
    }
    return result


def create_inference_model(
    *,
    config_file: str | Path,
    checkpoint_dir: str | Path | None,
    lon: Any,
    lat: Any,
    theta_deg: Any,
    freq: Any,
):
    model = create_jax_model_from_gin(config_file)
    theta_rad = ((180.0 - np.asarray(theta_deg, dtype=np.float32)) % 360.0) * np.pi / 180.0
    model.set_wave_environment(
        lon=np.asarray(lon, dtype=np.float32),
        lat=np.asarray(lat, dtype=np.float32),
        theta=np.asarray(theta_rad, dtype=np.float32),
        freq=np.asarray(freq, dtype=np.float32),
    )
    if checkpoint_dir is not None:
        _restore_inference_checkpoint(model, checkpoint_dir)
    else:
        _set_inference_mode(model)
    return model


def place_step_data(data: Any, model: Any, *, sharding: Any = None) -> Any:
    """Place step data on device: single-device or sharded.

    Parameters
    ----------
    data : Any
        Raw data (numpy, torch tensor, or JAX array).
    model : Any
        NNX model (used for single-device target resolution).
    sharding : NamedSharding, optional
        If provided, data is placed with this sharding (distributed path).
        If ``None``, falls back to ``align_to_model_device`` (single-device).
    """
    if sharding is not None:
        arr = stage_value(data)
        return jtu.tree_map(
            lambda leaf: jax.device_put(leaf, sharding) if isinstance(leaf, jax.Array) else leaf,
            arr,
        )
    return align_to_model_device(data, model)


__all__ = [
    "align_to_model_device",
    "compute_stokes_drift_vector_jax",
    "compute_wave_parameters_pair_and_nan_jax",
    "compute_wave_parameters_jax",
    "create_inference_model",
    "device_to_host",
    "infer_single_step",
    "infer_single_step_compiled",
    "place_step_data",
    "rollout_batch",
    "run_batch_inference",
]
