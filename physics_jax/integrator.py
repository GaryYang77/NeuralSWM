# -*- coding: utf-8 -*-
"""Pure JAX operator-splitting integrators for NeuralWave."""

import math
from typing import Callable, Optional

import gin
import jax
import jax.numpy as jnp

from .boundary import apply_boundary_condition, update_absorb_boundary
from .tendencies import k_tendency, theta_tendency, x_tendency, y_tendency


TendencyFn = Callable[..., jax.Array]
BoundaryFn = Callable[[jax.Array], jax.Array]
ApplyBoundaryFn = Callable[[jax.Array, jax.Array, jax.Array], jax.Array]
StotAdvanceFn = Callable[..., jax.Array]


def _gcd(a: int, b: int) -> int:
    return math.gcd(a, b)


def _as_grid_field(value, dtype) -> jax.Array:
    array = jnp.asarray(value, dtype=dtype)
    while array.ndim < 5:
        array = jnp.expand_dims(array, axis=-1)
    if array.shape[-2] != 1 or array.shape[-1] != 1:
        array = array[..., :1, :1]
    return array


def _compute_depth_gradients(depth: jax.Array, metadata: dict) -> tuple[jax.Array, jax.Array]:
    depth_3d = jnp.squeeze(jnp.squeeze(depth, axis=-1), axis=-1)

    depthx = jnp.pad(depth_3d, ((0, 0), (1, 1), (0, 0)), mode="wrap")
    depthy = jnp.pad(depth_3d, ((0, 0), (0, 0), (1, 1)), mode="edge")

    Dlon = _as_grid_field(metadata["Dlon"], depth.dtype)
    Dlat = _as_grid_field(metadata["Dlat"], depth.dtype)

    DdDx = 0.5 * ((depthx[:, 2:, :] - depthx[:, 1:-1, :]) + (depthx[:, 1:-1, :] - depthx[:, :-2, :]))
    DdDy = 0.5 * ((depthy[:, :, 2:] - depthy[:, :, 1:-1]) + (depthy[:, :, 1:-1] - depthy[:, :, :-2]))

    DdDx = jnp.expand_dims(jnp.expand_dims(DdDx, axis=-1), axis=-1) / Dlon
    DdDy = jnp.expand_dims(jnp.expand_dims(DdDy, axis=-1), axis=-1) / Dlat

    if metadata["coordinate_type"] == "Spherical":
        cosLAT = _as_grid_field(metadata["cosLAT"], depth.dtype)
        r_earth = jnp.asarray(metadata["r_earth"], dtype=depth.dtype)
        DdDx = DdDx / (r_earth * cosLAT)
        DdDy = DdDy / r_earth

    land_mask = depth > 0
    return DdDx * land_mask, DdDy * land_mask


def _sanitize_physics_fields(metadata: dict, land_mask: jax.Array) -> dict:
    expanded_land_mask = jnp.broadcast_to(land_mask, jnp.asarray(metadata["wavenum"]).shape)
    wavenum = jnp.where(expanded_land_mask, jnp.asarray(metadata["wavenum"]), 0.0)
    Cg = jnp.where(expanded_land_mask, jnp.asarray(metadata["Cg"]), 0.0)
    return {
        **metadata,
        "wavenum": jnp.nan_to_num(wavenum, nan=0.0, posinf=0.0, neginf=0.0),
        "Cg": jnp.nan_to_num(Cg, nan=0.0, posinf=0.0, neginf=0.0),
    }


def _compute_should_mask(num_steps: int, dt_min: int, dt: float, dtype) -> jax.Array:
    if dt <= 0:
        return jnp.zeros((num_steps,), dtype=bool)
    step_indices = jnp.arange(1, num_steps + 1, dtype=dtype)
    return jnp.mod(step_indices * jnp.asarray(dt_min, dtype=dtype), jnp.asarray(dt, dtype=dtype)) < 1e-5


def _update_interior(spectra: jax.Array, update: jax.Array) -> jax.Array:
    updated = spectra.at[:, 1:-1, 1:-1, :, :].add(update)
    return jnp.clip(updated, min=0.0)


@gin.register
def simple_stot_integrator(
    spectra: jax.Array,
    stot: jax.Array,
    dt: float,
    metadata: dict,
    mask: jax.Array,
) -> jax.Array:
    """Simple explicit source-term update matching the PyTorch baseline integrator."""
    del metadata
    update_term = stot * (jnp.asarray(dt, dtype=spectra.dtype) * 0.01)
    updated_spectra = spectra + update_term
    mask_expanded = jnp.expand_dims(jnp.expand_dims(mask.astype(bool), axis=-1), axis=-1)
    mask_expanded = jnp.broadcast_to(mask_expanded, spectra.shape)
    return jnp.where(mask_expanded, updated_spectra, spectra)


@gin.configurable("JaxModelAdvance")
def model_advance(
    spectra: jax.Array,
    stot: jax.Array,
    depth: jax.Array,
    metadata: dict,
    mask: jax.Array,
    boundary_condition: jax.Array,
    x_tendency_fn: TendencyFn = x_tendency,
    y_tendency_fn: TendencyFn = y_tendency,
    th_tendency_fn: TendencyFn = theta_tendency,
    k_tendency_fn: TendencyFn = k_tendency,
    stot_advance: StotAdvanceFn = simple_stot_integrator,
    boundary_update_func: BoundaryFn = update_absorb_boundary,
    apply_boundary_func: ApplyBoundaryFn = apply_boundary_condition,
) -> jax.Array:
    """Integrate wave spectra with operator splitting using jax.lax.fori_loop."""
    yfirst_initial = metadata.get("yfirst", True)
    dt_global = metadata.get("dt_global", 3600)
    dt_x = metadata.get("dt_x", 1800)
    dt_y = metadata.get("dt_y", 1800)
    dt_th = metadata.get("dt_th", 600)
    dt_k = metadata.get("dt_k", 600)
    dt_stot = metadata.get("dt_stot", 300)

    land_mask = depth > 0
    DdDx, DdDy = _compute_depth_gradients(depth, metadata)
    physics_metadata = _sanitize_physics_fields(metadata, land_mask)

    active_dts = [int(dt) for dt in [dt_x, dt_y, dt_th, dt_k, dt_stot] if dt > 0]
    if not active_dts:
        return spectra

    dt_min = active_dts[0]
    for dt_value in active_dts[1:]:
        dt_min = _gcd(dt_min, dt_value)
    num_steps = int(round(dt_global / dt_min))

    should_integrate_x = _compute_should_mask(num_steps, dt_min, dt_x, spectra.dtype)
    should_integrate_y = _compute_should_mask(num_steps, dt_min, dt_y, spectra.dtype)
    should_integrate_th = _compute_should_mask(num_steps, dt_min, dt_th, spectra.dtype)
    should_integrate_k = _compute_should_mask(num_steps, dt_min, dt_k, spectra.dtype)
    should_integrate_stot = _compute_should_mask(num_steps, dt_min, dt_stot, spectra.dtype)

    prior_x_steps = jnp.concatenate(
        [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(should_integrate_x[:-1].astype(jnp.int32))]
    )
    prior_y_steps = jnp.concatenate(
        [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(should_integrate_y[:-1].astype(jnp.int32))]
    )

    def spatial_y_then_x(spectra_state: jax.Array, step_idx: int) -> jax.Array:
        spectra_pre_y = apply_boundary_func(spectra_state, boundary_condition, mask)
        y_tend = y_tendency_fn(spectra_pre_y, dt=dt_y, metadata=physics_metadata, land_mask=land_mask)
        update_y = jnp.where(should_integrate_y[step_idx], dt_y * y_tend, jnp.zeros_like(y_tend))
        spectra_after_y = boundary_update_func(jnp.clip(spectra_pre_y + update_y, min=0.0))

        spectra_pre_x_after_y = apply_boundary_func(spectra_after_y, boundary_condition, mask)
        x_tend_after_y = x_tendency_fn(
            spectra_pre_x_after_y,
            dt=dt_x,
            metadata=physics_metadata,
            land_mask=land_mask,
        )
        update_x_after_y = jnp.where(should_integrate_x[step_idx], dt_x * x_tend_after_y, jnp.zeros_like(x_tend_after_y))
        return boundary_update_func(jnp.clip(spectra_pre_x_after_y + update_x_after_y, min=0.0))

    def spatial_x_then_y(spectra_state: jax.Array, step_idx: int) -> jax.Array:
        spectra_pre_x = apply_boundary_func(spectra_state, boundary_condition, mask)
        x_tend = x_tendency_fn(spectra_pre_x, dt=dt_x, metadata=physics_metadata, land_mask=land_mask)
        update_x = jnp.where(should_integrate_x[step_idx], dt_x * x_tend, jnp.zeros_like(x_tend))
        spectra_after_x = boundary_update_func(jnp.clip(spectra_pre_x + update_x, min=0.0))

        spectra_pre_y_after_x = apply_boundary_func(spectra_after_x, boundary_condition, mask)
        y_tend_after_x = y_tendency_fn(
            spectra_pre_y_after_x,
            dt=dt_y,
            metadata=physics_metadata,
            land_mask=land_mask,
        )
        update_y_after_x = jnp.where(should_integrate_y[step_idx], dt_y * y_tend_after_x, jnp.zeros_like(y_tend_after_x))
        return boundary_update_func(jnp.clip(spectra_pre_y_after_x + update_y_after_x, min=0.0))

    def step_fn(step_idx: int, spectra_state: jax.Array) -> jax.Array:
        th_tend_1 = th_tendency_fn(
            spectra_state,
            dt=dt_th,
            metadata=physics_metadata,
            depth=depth,
            DdDx=DdDx,
            DdDy=DdDy,
        )
        update_th_1 = jnp.where(
            should_integrate_th[step_idx],
            0.5 * dt_th * th_tend_1,
            jnp.zeros_like(th_tend_1),
        )
        spectra_state = _update_interior(spectra_state, update_th_1)

        k_tend_1 = k_tendency_fn(
            spectra_state,
            dt=dt_k,
            metadata=physics_metadata,
            depth=depth,
            DdDx=DdDx,
            DdDy=DdDy,
        )
        update_k_1 = jnp.where(
            should_integrate_k[step_idx],
            0.5 * dt_k * k_tend_1,
            jnp.zeros_like(k_tend_1),
        )
        spectra_state = _update_interior(spectra_state, update_k_1)

        yfirst_current = ((prior_x_steps[step_idx] + prior_y_steps[step_idx]) % 2 == 0) == yfirst_initial
        spectra_y_first = spatial_y_then_x(spectra_state, step_idx)
        spectra_x_first = spatial_x_then_y(spectra_state, step_idx)
        spectra_state = jnp.where(yfirst_current, spectra_y_first, spectra_x_first)

        th_tend_2 = th_tendency_fn(
            spectra_state,
            dt=dt_th,
            metadata=physics_metadata,
            depth=depth,
            DdDx=DdDx,
            DdDy=DdDy,
        )
        update_th_2 = jnp.where(
            should_integrate_th[step_idx],
            0.5 * dt_th * th_tend_2,
            jnp.zeros_like(th_tend_2),
        )
        spectra_state = _update_interior(spectra_state, update_th_2)

        k_tend_2 = k_tendency_fn(
            spectra_state,
            dt=dt_k,
            metadata=physics_metadata,
            depth=depth,
            DdDx=DdDx,
            DdDy=DdDy,
        )
        update_k_2 = jnp.where(
            should_integrate_k[step_idx],
            0.5 * dt_k * k_tend_2,
            jnp.zeros_like(k_tend_2),
        )
        spectra_state = _update_interior(spectra_state, update_k_2)

        def integrate_stot(current_spectra: jax.Array) -> jax.Array:
            updated = boundary_update_func(current_spectra)
            updated = apply_boundary_func(updated, boundary_condition, mask)
            updated = stot_advance(updated, stot, dt=dt_stot, metadata=physics_metadata, mask=mask)
            return jnp.clip(updated, min=0.0)

        return jax.lax.cond(should_integrate_stot[step_idx], integrate_stot, lambda value: value, spectra_state)

    spectra = jax.lax.fori_loop(0, num_steps, step_fn, spectra)
    spectra = boundary_update_func(spectra)
    spectra = apply_boundary_func(spectra, boundary_condition, mask)
    return jnp.clip(spectra, min=0.0)


__all__ = [
    "model_advance",
    "simple_stot_integrator",
]