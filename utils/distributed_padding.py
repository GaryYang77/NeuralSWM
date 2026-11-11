# -*- coding: utf-8 -*-
"""Reversible spatial padding for odd-sized distributed grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh


@dataclass(frozen=True)
class SpatialPaddingPlan:
    """Describe a reversible pad from the original grid to a sharding-safe grid."""

    original_shape: tuple[int, int]
    padded_shape: tuple[int, int]

    @property
    def original_nlon(self) -> int:
        return int(self.original_shape[0])

    @property
    def original_nlat(self) -> int:
        return int(self.original_shape[1])

    @property
    def padded_nlon(self) -> int:
        return int(self.padded_shape[0])

    @property
    def padded_nlat(self) -> int:
        return int(self.padded_shape[1])

    @property
    def lon_pad(self) -> int:
        return self.padded_nlon - self.original_nlon

    @property
    def lat_pad(self) -> int:
        return self.padded_nlat - self.original_nlat

    @property
    def is_noop(self) -> bool:
        return self.lon_pad == 0 and self.lat_pad == 0


def _pad_to_multiple(size: int, multiple: int) -> int:
    if multiple <= 1:
        return size
    remainder = size % multiple
    if remainder == 0:
        return size
    return size + multiple - remainder


def spatial_multiples_for_mesh(mesh: Mesh) -> tuple[int, int]:
    """Return the divisibility requirements for (Nlon, Nlat)."""
    if len(mesh.axis_names) == 1:
        return (1, 1)
    if len(mesh.axis_names) == 2:
        spatial_axis = mesh.axis_names[1]
        return (int(mesh.shape[spatial_axis]), 1)
    if len(mesh.axis_names) == 3:
        lon_axis = mesh.axis_names[1]
        lat_axis = mesh.axis_names[2]
        return (int(mesh.shape[lon_axis]), int(mesh.shape[lat_axis]))
    raise ValueError(f"Unsupported mesh rank {len(mesh.axis_names)}")


def create_spatial_padding_plan(
    original_shape: tuple[int, int],
    *,
    lon_multiple: int = 1,
    lat_multiple: int = 1,
) -> SpatialPaddingPlan:
    """Create a padding plan that rounds spatial dims up to the requested multiples."""
    original_nlon, original_nlat = (int(original_shape[0]), int(original_shape[1]))
    padded_nlon = _pad_to_multiple(original_nlon, lon_multiple)
    padded_nlat = _pad_to_multiple(original_nlat, lat_multiple)
    return SpatialPaddingPlan(
        original_shape=(original_nlon, original_nlat),
        padded_shape=(padded_nlon, padded_nlat),
    )


def create_spatial_padding_plan_for_mesh(
    original_shape: tuple[int, int],
    mesh: Mesh,
) -> SpatialPaddingPlan:
    lon_multiple, lat_multiple = spatial_multiples_for_mesh(mesh)
    return create_spatial_padding_plan(
        original_shape,
        lon_multiple=lon_multiple,
        lat_multiple=lat_multiple,
    )


def _pad_impl(array: Any, pad_width: list[tuple[int, int]], mode: str, constant_values: Any = None):
    if isinstance(array, jax.Array):
        if constant_values is None:
            return jnp.pad(array, pad_width, mode=mode)
        return jnp.pad(array, pad_width, mode=mode, constant_values=constant_values)

    base = np.asarray(array)
    if constant_values is None:
        return np.pad(base, pad_width, mode=mode)
    return np.pad(base, pad_width, mode=mode, constant_values=constant_values)


def _pad_axis(array: Any, axis: int, pad_after: int, mode: str, constant_values: Any = None):
    if pad_after <= 0:
        return array
    pad_width = [(0, 0)] * array.ndim
    pad_width[axis] = (0, pad_after)
    return _pad_impl(array, pad_width, mode, constant_values=constant_values)


def _slice_axis(array: Any, axis: int, stop: int):
    slicer = [slice(None)] * array.ndim
    slicer[axis] = slice(0, stop)
    return array[tuple(slicer)]


def _scalar_like(array: Any, value: Any):
    dtype = getattr(array, "dtype", None)
    if dtype is None:
        return value
    if isinstance(array, jax.Array):
        return jnp.asarray(value, dtype=dtype)
    return np.asarray(value, dtype=dtype).item()


def _clear_padded_region(array: Any, plan: SpatialPaddingPlan, spatial_axes: tuple[int, int], fill_value: Any):
    value = array
    lon_axis, lat_axis = spatial_axes
    fill = _scalar_like(array, fill_value)

    if plan.lon_pad > 0:
        slicer = [slice(None)] * value.ndim
        slicer[lon_axis] = slice(plan.original_nlon, None)
        if isinstance(value, jax.Array):
            value = value.at[tuple(slicer)].set(fill)
        else:
            value = np.array(value, copy=True)
            value[tuple(slicer)] = fill

    if plan.lat_pad > 0:
        slicer = [slice(None)] * value.ndim
        slicer[lat_axis] = slice(plan.original_nlat, None)
        if isinstance(value, jax.Array):
            value = value.at[tuple(slicer)].set(fill)
        else:
            if value is array:
                value = np.array(value, copy=True)
            value[tuple(slicer)] = fill

    return value


def pad_spatial_array(
    array: Any,
    plan: SpatialPaddingPlan,
    spatial_axes: tuple[int, int],
    *,
    lon_mode: str = "wrap",
    lat_mode: str = "edge",
):
    """Pad a tensor whose spatial axes are (Nlon, Nlat)."""
    if plan.is_noop:
        return array

    lon_axis, lat_axis = spatial_axes
    value = _pad_axis(array, lon_axis, plan.lon_pad, lon_mode)
    value = _pad_axis(value, lat_axis, plan.lat_pad, lat_mode)
    return value


def unpad_spatial_array(array: Any, plan: SpatialPaddingPlan, spatial_axes: tuple[int, int]):
    """Undo a spatial pad and return the original (Nlon, Nlat) window."""
    if plan.is_noop:
        return array

    lon_axis, lat_axis = spatial_axes
    value = _slice_axis(array, lon_axis, plan.original_nlon)
    value = _slice_axis(value, lat_axis, plan.original_nlat)
    return value


def pad_training_batch(batch: tuple[Any, ...], plan: SpatialPaddingPlan) -> tuple[Any, ...]:
    """Pad the standard 6-element training batch tuple."""
    if plan.is_noop:
        return batch

    spec_ini, forcings, bathy, targets, mask, sparse_mask, *rest = batch
    bathy_axes = (2, 3) if getattr(bathy, "ndim", 0) >= 4 else (1, 2)

    padded_mask = pad_spatial_array(mask, plan, (2, 3), lon_mode="wrap", lat_mode="edge")
    padded_sparse = pad_spatial_array(sparse_mask, plan, (2, 3), lon_mode="wrap", lat_mode="edge")
    padded_sparse = _clear_padded_region(padded_sparse, plan, (2, 3), False)
    if len(rest) >= 2 and getattr(rest[-2], "ndim", 0) == 4 and getattr(rest[-1], "ndim", 0) == 4:
        padded_altimetry = pad_spatial_array(rest[-2], plan, (2, 3), lon_mode="wrap", lat_mode="edge")
        padded_altimetry = _clear_padded_region(padded_altimetry, plan, (2, 3), np.nan)
        padded_altimetry_mask = pad_spatial_array(rest[-1], plan, (2, 3), lon_mode="wrap", lat_mode="edge")
        padded_altimetry_mask = _clear_padded_region(padded_altimetry_mask, plan, (2, 3), False)
        rest[-2:] = [padded_altimetry, padded_altimetry_mask]

    return (
        pad_spatial_array(spec_ini, plan, (2, 3), lon_mode="wrap", lat_mode="edge"),
        pad_spatial_array(forcings, plan, (2, 3), lon_mode="wrap", lat_mode="edge"),
        pad_spatial_array(bathy, plan, bathy_axes, lon_mode="wrap", lat_mode="edge"),
        pad_spatial_array(targets, plan, (2, 3), lon_mode="wrap", lat_mode="edge"),
        padded_mask,
        padded_sparse,
        *rest,
    )


def unpad_training_batch(batch: tuple[Any, ...], plan: SpatialPaddingPlan) -> tuple[Any, ...]:
    """Undo a spatial pad on the standard 6-element training batch tuple."""
    if plan.is_noop:
        return batch

    spec_ini, forcings, bathy, targets, mask, sparse_mask, *rest = batch
    bathy_axes = (2, 3) if getattr(bathy, "ndim", 0) >= 4 else (1, 2)
    if len(rest) >= 2 and getattr(rest[-2], "ndim", 0) == 4 and getattr(rest[-1], "ndim", 0) == 4:
        rest[-2] = unpad_spatial_array(rest[-2], plan, (2, 3))
        rest[-1] = unpad_spatial_array(rest[-1], plan, (2, 3))
    return (
        unpad_spatial_array(spec_ini, plan, (2, 3)),
        unpad_spatial_array(forcings, plan, (2, 3)),
        unpad_spatial_array(bathy, plan, bathy_axes),
        unpad_spatial_array(targets, plan, (2, 3)),
        unpad_spatial_array(mask, plan, (2, 3)),
        unpad_spatial_array(sparse_mask, plan, (2, 3)),
        *rest,
    )


def pad_metadata_arrays(metadata: dict[str, Any], plan: SpatialPaddingPlan) -> dict[str, Any]:
    """Pad model metadata directly so the original grid values stay unchanged."""
    if plan.is_noop:
        return dict(metadata)

    padded: dict[str, Any] = {}
    for key, value in metadata.items():
        updated = value
        shape = getattr(value, "shape", None)
        if shape is not None:
            if len(shape) > 1 and int(shape[1]) == plan.original_nlon:
                updated = _pad_axis(updated, 1, plan.lon_pad, "wrap")
            if len(shape) > 2 and int(shape[2]) == plan.original_nlat:
                updated = _pad_axis(updated, 2, plan.lat_pad, "edge")
        padded[key] = updated
    return padded


def pad_model_spatial_metadata(model: Any, plan: SpatialPaddingPlan):
    """Mutate model.metadata in-place to the padded spatial shape."""
    if plan.is_noop:
        return model
    model.metadata = pad_metadata_arrays(model.metadata, plan)
    return model


def make_boundary_condition(
    target_step: jax.Array,
    *,
    original_spatial_shape: tuple[int, int] | None = None,
) -> jax.Array:
    """Build a boundary condition tensor, preserving the original domain boundary when padded."""
    if original_spatial_shape is None:
        boundary_condition = jnp.array(target_step, copy=True)
        return boundary_condition.at[:, 1:-1, 1:-1, :, :].set(0.0)

    original_nlon = jnp.asarray(original_spatial_shape[0], dtype=jnp.int32)
    original_nlat = jnp.asarray(original_spatial_shape[1], dtype=jnp.int32)
    lon_index = jnp.arange(target_step.shape[1], dtype=jnp.int32)[:, None]
    lat_index = jnp.arange(target_step.shape[2], dtype=jnp.int32)[None, :]

    within_original = (lon_index < original_nlon) & (lat_index < original_nlat)
    on_original_boundary = within_original & (
        (lon_index == 0)
        | (lon_index == original_nlon - 1)
        | (lat_index == 0)
        | (lat_index == original_nlat - 1)
    )
    boundary_mask = on_original_boundary[None, :, :, None, None]
    zeros = jnp.zeros((), dtype=target_step.dtype)
    return jnp.where(boundary_mask, target_step, zeros)


__all__ = [
    "SpatialPaddingPlan",
    "create_spatial_padding_plan",
    "create_spatial_padding_plan_for_mesh",
    "make_boundary_condition",
    "pad_metadata_arrays",
    "pad_model_spatial_metadata",
    "pad_spatial_array",
    "pad_training_batch",
    "spatial_multiples_for_mesh",
    "unpad_spatial_array",
    "unpad_training_batch",
]
