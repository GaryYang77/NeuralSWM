# -*- coding: utf-8 -*-
"""Helpers for odd-grid spatial cropping in distributed mode."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from jax.sharding import Mesh


@dataclass(frozen=True)
class SpatialCropPlan:
    """Describe a reversible crop from the original grid to a sharding-safe grid."""

    original_shape: tuple[int, int]
    cropped_shape: tuple[int, int]

    @property
    def original_nlon(self) -> int:
        return int(self.original_shape[0])

    @property
    def original_nlat(self) -> int:
        return int(self.original_shape[1])

    @property
    def cropped_nlon(self) -> int:
        return int(self.cropped_shape[0])

    @property
    def cropped_nlat(self) -> int:
        return int(self.cropped_shape[1])

    @property
    def lon_crop(self) -> int:
        return self.original_nlon - self.cropped_nlon

    @property
    def lat_crop(self) -> int:
        return self.original_nlat - self.cropped_nlat

    @property
    def is_noop(self) -> bool:
        return self.lon_crop == 0 and self.lat_crop == 0


def _crop_to_multiple(size: int, multiple: int) -> int:
    if multiple <= 1:
        return size

    remainder = size % multiple
    if remainder == 0:
        return size

    cropped = size - remainder
    if cropped <= 0:
        raise ValueError(
            f"Cannot crop spatial size {size} to a positive multiple of {multiple}"
        )
    return cropped


def _spatial_multiples_for_mesh(mesh: Mesh) -> tuple[int, int]:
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


def create_spatial_crop_plan(
    original_shape: tuple[int, int],
    *,
    lon_multiple: int = 1,
    lat_multiple: int = 1,
) -> SpatialCropPlan:
    """Create a crop plan that rounds spatial dims down to the requested multiples."""
    original_nlon, original_nlat = (int(original_shape[0]), int(original_shape[1]))
    cropped_nlon = _crop_to_multiple(original_nlon, lon_multiple)
    cropped_nlat = _crop_to_multiple(original_nlat, lat_multiple)
    return SpatialCropPlan(
        original_shape=(original_nlon, original_nlat),
        cropped_shape=(cropped_nlon, cropped_nlat),
    )


def create_spatial_crop_plan_for_mesh(
    original_shape: tuple[int, int],
    mesh: Mesh,
) -> SpatialCropPlan:
    lon_multiple, lat_multiple = _spatial_multiples_for_mesh(mesh)
    return create_spatial_crop_plan(
        original_shape,
        lon_multiple=lon_multiple,
        lat_multiple=lat_multiple,
    )


def _slice_axis(array: Any, axis: int, stop: int):
    slicer = [slice(None)] * array.ndim
    slicer[axis] = slice(0, stop)
    return array[tuple(slicer)]


def crop_spatial_array(array: Any, plan: SpatialCropPlan, spatial_axes: tuple[int, int]):
    """Crop a tensor whose spatial axes are (Nlon, Nlat)."""
    if plan.is_noop:
        return array

    lon_axis, lat_axis = spatial_axes
    value = _slice_axis(array, lon_axis, plan.cropped_nlon)
    value = _slice_axis(value, lat_axis, plan.cropped_nlat)
    return value


def crop_training_batch(batch: tuple[Any, ...], plan: SpatialCropPlan) -> tuple[Any, ...]:
    """Crop the standard training/inference batch tuple along spatial axes."""
    if plan.is_noop:
        return batch

    spec_ini, forcings, bathy, targets, mask, sparse_mask, *rest = batch
    bathy_axes = (2, 3) if getattr(bathy, "ndim", 0) >= 4 else (1, 2)
    if len(rest) >= 2 and getattr(rest[-2], "ndim", 0) == 4 and getattr(rest[-1], "ndim", 0) == 4:
        rest[-2] = crop_spatial_array(rest[-2], plan, (2, 3))
        rest[-1] = crop_spatial_array(rest[-1], plan, (2, 3))
    return (
        crop_spatial_array(spec_ini, plan, (2, 3)),
        crop_spatial_array(forcings, plan, (2, 3)),
        crop_spatial_array(bathy, plan, bathy_axes),
        crop_spatial_array(targets, plan, (2, 3)),
        crop_spatial_array(mask, plan, (2, 3)),
        crop_spatial_array(sparse_mask, plan, (2, 3)),
        *rest,
    )


def crop_metadata_arrays(metadata: dict[str, Any], plan: SpatialCropPlan) -> dict[str, Any]:
    """Crop model metadata directly so the model only sees the cropped grid."""
    if plan.is_noop:
        return dict(metadata)

    cropped: dict[str, Any] = {}
    for key, value in metadata.items():
        updated = value
        shape = getattr(value, "shape", None)
        if shape is not None:
            if len(shape) > 1 and int(shape[1]) == plan.original_nlon:
                updated = _slice_axis(updated, 1, plan.cropped_nlon)
            if len(shape) > 2 and int(shape[2]) == plan.original_nlat:
                updated = _slice_axis(updated, 2, plan.cropped_nlat)
        cropped[key] = updated
    return cropped


def crop_model_spatial_metadata(model: Any, plan: SpatialCropPlan):
    """Mutate model.metadata in-place to the cropped spatial shape."""
    if plan.is_noop:
        return model
    model.metadata = crop_metadata_arrays(model.metadata, plan)
    return model


def crop_coordinate_arrays(lon: Any, lat: Any, plan: SpatialCropPlan) -> tuple[Any, Any]:
    """Crop 1D lon/lat coordinate vectors to match the cropped grid."""
    if plan.is_noop:
        return lon, lat
    return (
        _slice_axis(lon, 0, plan.cropped_nlon),
        _slice_axis(lat, 0, plan.cropped_nlat),
    )


__all__ = [
    "SpatialCropPlan",
    "create_spatial_crop_plan",
    "create_spatial_crop_plan_for_mesh",
    "crop_coordinate_arrays",
    "crop_metadata_arrays",
    "crop_model_spatial_metadata",
    "crop_spatial_array",
    "crop_training_batch",
]
