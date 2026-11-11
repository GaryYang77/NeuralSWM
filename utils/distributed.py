# -*- coding: utf-8 -*-
"""Distributed mesh, sharding and state utilities for NeuralSWM.

Provides Mesh creation, sharding specification, batch sharding, and state
replication utilities built on JAX SPMD (``jax.sharding.Mesh`` +
``NamedSharding``).  All helpers are designed to degrade gracefully to
single-device semantics when ``mesh.shape`` is ``(1,)`` or ``(1, 1, ...)``.

Usage example
-------------
>>> mesh = create_device_mesh((2,), ("data",))
>>> shardings = get_data_parallel_shardings(mesh)
>>> sharded_batch = shard_batch(batch, shardings["batch"])
"""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from utils.distributed_cropping import (
    SpatialCropPlan,
    create_spatial_crop_plan_for_mesh,
    crop_coordinate_arrays,
    crop_model_spatial_metadata,
    crop_spatial_array,
    crop_training_batch,
)
from utils.distributed_padding import (
    SpatialPaddingPlan,
    create_spatial_padding_plan_for_mesh,
    pad_model_spatial_metadata,
    pad_spatial_array,
    pad_training_batch,
)

logger = logging.getLogger(__name__)
OddGridStrategy = Literal["crop", "pad", "none"]

# ---------------------------------------------------------------------------
# CPU multi-device simulation (testing only)
# ---------------------------------------------------------------------------

_CPU_DEVICE_COUNT_CONFIGURED = False


def setup_multi_device_cpu(n_devices: int) -> None:
    """Configure XLA to expose *n_devices* logical CPU devices.

    **Must** be called before any JAX computation or device query.
    Intended for unit-test environments that lack physical multi-GPU setups.
    """
    global _CPU_DEVICE_COUNT_CONFIGURED  # noqa: PLW0603
    if _CPU_DEVICE_COUNT_CONFIGURED:
        return
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={n_devices}"
    )
    _CPU_DEVICE_COUNT_CONFIGURED = True


# ---------------------------------------------------------------------------
# Mesh creation
# ---------------------------------------------------------------------------


def create_device_mesh(
    mesh_shape: tuple[int, ...],
    axis_names: tuple[str, ...],
    *,
    devices: list[Any] | None = None,
) -> Mesh:
    """Create a :class:`jax.sharding.Mesh` from available JAX devices.

    Parameters
    ----------
    mesh_shape:
        Shape of the device mesh.  The product of all dimensions must equal the
        number of available devices.  Examples:

        * ``(N,)`` with ``axis_names=("data",)`` — pure data parallelism.
        * ``(D, S)`` with ``axis_names=("data", "spatial")`` — data + spatial.
    axis_names:
        Logical axis names (one per dimension of *mesh_shape*).
    devices:
        Optional explicit device list.  Defaults to ``jax.devices()``.

    Returns
    -------
    Mesh
        A ``jax.sharding.Mesh`` spanning the requested topology.

    Raises
    ------
    ValueError
        If the product of *mesh_shape* does not match the device count, or if
        *mesh_shape* and *axis_names* have different lengths.
    """
    if len(mesh_shape) != len(axis_names):
        raise ValueError(
            f"mesh_shape has {len(mesh_shape)} dims but axis_names has "
            f"{len(axis_names)} entries"
        )

    if devices is None:
        devices = jax.devices()

    n_devices = len(devices)
    mesh_size = 1
    for s in mesh_shape:
        mesh_size *= s

    if mesh_size != n_devices:
        raise ValueError(
            f"mesh_shape {mesh_shape} requires {mesh_size} devices, "
            f"but {n_devices} devices are available"
        )

    device_array = np.array(devices).reshape(mesh_shape)
    return Mesh(device_array, axis_names)


# ---------------------------------------------------------------------------
# Sharding specification helpers
# ---------------------------------------------------------------------------


def get_data_parallel_shardings(mesh: Mesh) -> dict[str, Any]:
    """Return sharding specs for **data-parallel-only** mode.

    The first mesh axis (``mesh.axis_names[0]``) is used to shard the batch
    dimension of every tensor.  All other dimensions are replicated.

    Returns a dict with keys:

    * ``"batch"``  — a list of :class:`NamedSharding` objects, one per
      position in the training batch tuple. Optional altimetry observations
      follow the six legacy fields.
    * ``"params"`` — fully-replicated :class:`NamedSharding` for model
      parameters.
    """
    data_axis = mesh.axis_names[0]

    def _batch_sharding(ndim: int) -> NamedSharding:
        spec = [None] * ndim
        spec[0] = data_axis
        return NamedSharding(mesh, PartitionSpec(*spec))

    # Training batch: (spec_ini, forcings, bathy, targets, mask, sparse_mask)
    # Actual ndims:     6         5         5       6        5      5
    # spec_ini:    [B, 1, Nlon, Nlat, D, F]  (6D)
    # forcings:    [B, T, Nlon, Nlat, C]     (5D)
    # bathy:       [B, T, Nlon, Nlat, C]     (5D)
    # targets:     [B, T, Nlon, Nlat, D, F]  (6D)
    # mask:        [B, 1, Nlon, Nlat, 1]     (5D)
    # sparse_mask: [B, 1, Nlon, Nlat, 1]     (5D)
    batch_shardings = [
        _batch_sharding(6),  # spec_ini
        _batch_sharding(5),  # forcings
        _batch_sharding(5),  # bathy
        _batch_sharding(6),  # targets
        _batch_sharding(5),  # mask
        _batch_sharding(5),  # sparse_mask
        _batch_sharding(4),  # optional altimetry_swh
        _batch_sharding(4),  # optional altimetry_mask
    ]

    params_sharding = NamedSharding(mesh, PartitionSpec())

    return {
        "batch": batch_shardings,
        "params": params_sharding,
    }


def get_spatial_shardings(mesh: Mesh) -> dict[str, Any]:
    """Return sharding specs for **data + spatial** mode.

    Expects a mesh with at least 2 axes.  The first axis shards the batch
    dimension; the remaining axis/axes shard spatial (lon / lat) dimensions.

    NeuralWave tensor convention: ``[B, Nlon, Nlat, D, F]`` for spectra.

    Returns the same dict structure as :func:`get_data_parallel_shardings`.
    """
    if len(mesh.axis_names) < 2:
        raise ValueError(
            "Spatial sharding requires a mesh with ≥ 2 axes; "
            f"got axis_names={mesh.axis_names}"
        )

    data_axis = mesh.axis_names[0]

    # Raw batch shapes (before any squeeze):
    # spec_ini:    [B, 1, Nlon, Nlat, D, F]   (6D)
    # forcings:    [B, T, Nlon, Nlat, C]       (5D)
    # bathy:       [B, T, Nlon, Nlat, C]       (5D)
    # targets:     [B, T, Nlon, Nlat, D, F]    (6D)
    # mask:        [B, 1, Nlon, Nlat, 1]       (5D)
    # sparse_mask: [B, 1, Nlon, Nlat, 1]       (5D)
    # Spatial dims are at index 2,3 for 6D and 2,3 for 5D.

    if len(mesh.axis_names) == 2:
        # 2D mesh: (data, spatial) — spatial axis shards Nlon
        spatial_axis = mesh.axis_names[1]
        spectra_6d = PartitionSpec(data_axis, None, spatial_axis, None, None, None)
        forcing_5d = PartitionSpec(data_axis, None, spatial_axis, None, None)
        mask_5d = PartitionSpec(data_axis, None, spatial_axis, None, None)
        altimetry_4d = PartitionSpec(data_axis, None, spatial_axis, None)
    elif len(mesh.axis_names) == 3:
        # 3D mesh: (data, lon, lat)
        lon_axis = mesh.axis_names[1]
        lat_axis = mesh.axis_names[2]
        spectra_6d = PartitionSpec(data_axis, None, lon_axis, lat_axis, None, None)
        forcing_5d = PartitionSpec(data_axis, None, lon_axis, lat_axis, None)
        mask_5d = PartitionSpec(data_axis, None, lon_axis, lat_axis, None)
        altimetry_4d = PartitionSpec(data_axis, None, lon_axis, lat_axis)
    else:
        raise ValueError(
            f"Unsupported mesh rank {len(mesh.axis_names)}; "
            "expected 2 (data, spatial) or 3 (data, lon, lat)"
        )

    # batch tuple order: spec_ini, forcings, bathy, targets, mask, sparse_mask
    batch_shardings = [
        NamedSharding(mesh, spectra_6d),   # spec_ini  (6D)
        NamedSharding(mesh, forcing_5d),   # forcings  (5D)
        NamedSharding(mesh, forcing_5d),   # bathy     (5D)
        NamedSharding(mesh, spectra_6d),   # targets   (6D)
        NamedSharding(mesh, mask_5d),      # mask      (5D)
        NamedSharding(mesh, mask_5d),      # sparse_mask (5D)
        NamedSharding(mesh, altimetry_4d), # optional altimetry_swh (4D)
        NamedSharding(mesh, altimetry_4d), # optional altimetry_mask (4D)
    ]

    params_sharding = NamedSharding(mesh, PartitionSpec())

    return {
        "batch": batch_shardings,
        "params": params_sharding,
    }


def get_shardings(mesh: Mesh) -> dict[str, Any]:
    """Auto-select sharding mode based on mesh rank.

    * 1D mesh → data-parallel only.
    * 2D / 3D mesh → data + spatial.
    """
    if len(mesh.axis_names) == 1:
        return get_data_parallel_shardings(mesh)
    return get_spatial_shardings(mesh)


# ---------------------------------------------------------------------------
# Odd-grid strategy helpers
# ---------------------------------------------------------------------------


def _pad_coordinate_array(array: Any, pad_after: int, mode: str):
    if pad_after <= 0:
        return array
    if isinstance(array, jax.Array):
        return jnp.pad(array, (0, pad_after), mode=mode)
    return np.pad(np.asarray(array), (0, pad_after), mode=mode)


def spatial_plan_kind(spatial_plan: SpatialCropPlan | SpatialPaddingPlan | None) -> str:
    if spatial_plan is None:
        return "none"
    if isinstance(spatial_plan, SpatialCropPlan):
        return "crop"
    if isinstance(spatial_plan, SpatialPaddingPlan):
        return "pad"
    raise TypeError(f"Unsupported spatial plan type: {type(spatial_plan)!r}")


def resolve_odd_grid_strategy(
    original_shape: tuple[int, int],
    mesh: Mesh,
    strategy: OddGridStrategy = "crop",
) -> SpatialCropPlan | SpatialPaddingPlan | None:
    """Resolve how odd spatial grids should be handled for a distributed mesh."""
    normalized = strategy.strip().lower()
    if normalized not in {"crop", "pad", "none"}:
        raise ValueError(f"Unsupported odd-grid strategy: {strategy!r}")

    padding_plan = create_spatial_padding_plan_for_mesh(original_shape, mesh)
    if padding_plan.is_noop:
        return None

    if normalized == "crop":
        return create_spatial_crop_plan_for_mesh(original_shape, mesh)
    if normalized == "pad":
        raise NotImplementedError(
            "Odd-grid strategy 'pad' is experimental and unstable. Use 'crop' instead."
        )
    raise ValueError(
        "Grid "
        f"{tuple(int(v) for v in original_shape)} is not divisible for mesh {mesh.shape}; "
        "use --odd-grid-strategy crop."
    )


def apply_spatial_transform(
    batch: tuple[Any, ...],
    spatial_plan: SpatialCropPlan | SpatialPaddingPlan | None,
) -> tuple[Any, ...]:
    """Apply the configured spatial transform to a standard batch tuple."""
    if spatial_plan is None:
        return batch
    if isinstance(spatial_plan, SpatialCropPlan):
        return crop_training_batch(batch, spatial_plan)
    if isinstance(spatial_plan, SpatialPaddingPlan):
        return pad_training_batch(batch, spatial_plan)
    raise TypeError(f"Unsupported spatial plan type: {type(spatial_plan)!r}")


def transform_model_spatial_metadata(
    model: Any,
    spatial_plan: SpatialCropPlan | SpatialPaddingPlan | None,
) -> Any:
    """Apply the configured spatial transform to model.metadata in-place."""
    if spatial_plan is None:
        return model
    if isinstance(spatial_plan, SpatialCropPlan):
        return crop_model_spatial_metadata(model, spatial_plan)
    if isinstance(spatial_plan, SpatialPaddingPlan):
        return pad_model_spatial_metadata(model, spatial_plan)
    raise TypeError(f"Unsupported spatial plan type: {type(spatial_plan)!r}")


def transform_spatial_array(
    array: Any,
    spatial_plan: SpatialCropPlan | SpatialPaddingPlan | None,
    spatial_axes: tuple[int, int],
    *,
    lon_mode: str = "wrap",
    lat_mode: str = "edge",
):
    """Apply the configured spatial transform to a single array."""
    if spatial_plan is None:
        return array
    if isinstance(spatial_plan, SpatialCropPlan):
        return crop_spatial_array(array, spatial_plan, spatial_axes)
    if isinstance(spatial_plan, SpatialPaddingPlan):
        return pad_spatial_array(
            array,
            spatial_plan,
            spatial_axes,
            lon_mode=lon_mode,
            lat_mode=lat_mode,
        )
    raise TypeError(f"Unsupported spatial plan type: {type(spatial_plan)!r}")


def transform_spatial_coordinates(
    lon: Any,
    lat: Any,
    spatial_plan: SpatialCropPlan | SpatialPaddingPlan | None,
) -> tuple[Any, Any]:
    """Apply the configured spatial transform to 1D lon/lat coordinates."""
    if spatial_plan is None:
        return lon, lat
    if isinstance(spatial_plan, SpatialCropPlan):
        return crop_coordinate_arrays(lon, lat, spatial_plan)
    if isinstance(spatial_plan, SpatialPaddingPlan):
        return (
            _pad_coordinate_array(lon, spatial_plan.lon_pad, "wrap"),
            _pad_coordinate_array(lat, spatial_plan.lat_pad, "edge"),
        )
    raise TypeError(f"Unsupported spatial plan type: {type(spatial_plan)!r}")


def spatial_plan_original_shape(
    spatial_plan: SpatialCropPlan | SpatialPaddingPlan | None,
) -> tuple[int, int] | None:
    """Return the original shape only when boundary remapping is required."""
    if isinstance(spatial_plan, SpatialPaddingPlan):
        return spatial_plan.original_shape
    return None


# ---------------------------------------------------------------------------
# Batch sharding
# ---------------------------------------------------------------------------


def shard_batch(
    batch: tuple[Any, ...],
    batch_shardings: list[NamedSharding],
) -> tuple[Any, ...]:
    """Distribute a training / inference batch across the device mesh.

    Each element of *batch* is placed on devices according to the
    corresponding entry in *batch_shardings* via ``jax.device_put``.

    Elements beyond the length of *batch_shardings* are passed through
    unchanged (e.g. metadata appended by the dataloader).
    """
    sharded = []
    for i, element in enumerate(batch):
        if i < len(batch_shardings):
            sharded.append(place_array_on_sharding(element, batch_shardings[i]))
        else:
            sharded.append(element)
    return tuple(sharded)


def place_array_on_sharding(array: Any, sharding: NamedSharding) -> Any:
    """Place a host or device array directly onto ``sharding``.

    Unlike ``stage_batch()`` in the single-device path, this helper avoids an
    intermediate move to the default accelerator before the distributed
    placement happens.
    """
    arr = array
    if isinstance(arr, np.ndarray):
        arr = jnp.asarray(arr)
    elif isinstance(arr, np.generic):
        arr = jnp.asarray(np.asarray(arr))

    if not isinstance(arr, (jax.Array, np.ndarray, np.generic)):
        return arr

    aligned_sharding = align_named_sharding_to_array(sharding, arr)
    return jax.device_put(arr, aligned_sharding)


def align_named_sharding_to_array(sharding: NamedSharding, array: Any) -> NamedSharding:
    """Trim or extend trailing replicated axes so the sharding matches *array*."""
    ndim = getattr(array, "ndim", None)
    if ndim is None:
        return sharding

    spec = tuple(sharding.spec)
    if ndim < len(spec):
        trailing = spec[ndim:]
        if any(axis is not None for axis in trailing):
            raise ValueError(
                f"Cannot align sharding spec {spec} to ndim={ndim}; trailing axes {trailing} are not fully replicated"
            )
        spec = spec[:ndim]
    elif ndim > len(spec):
        spec = spec + (None,) * (ndim - len(spec))

    if spec == tuple(sharding.spec):
        return sharding
    return NamedSharding(sharding.mesh, PartitionSpec(*spec))


# ---------------------------------------------------------------------------
# State replication
# ---------------------------------------------------------------------------


def replicate_state(state: Any, mesh: Mesh) -> Any:
    """Replicate a pytree of arrays across all devices in *mesh*.

    Typically used to broadcast model parameters after checkpoint restore so
    that every device holds an identical copy.
    """
    replicated = NamedSharding(mesh, PartitionSpec())

    def _replicate_leaf(leaf: Any) -> Any:
        if isinstance(leaf, (jax.Array, np.ndarray)):
            return jax.device_put(jnp.asarray(leaf), replicated)
        return leaf

    return jtu.tree_map(_replicate_leaf, state)


def replicate_model(model: Any, mesh: Mesh) -> Any:
    """Replicate all model parameters, batch-stats, and other arrays across *mesh*.

    Works in-place by updating the NNX model state.  Also replicates
    non-parameter arrays (e.g. wave environment metadata stored in the
    model) so that all JAX arrays seen by jitted code reside on the mesh.
    """
    from flax import nnx

    # Replicate tracked NNX state (Param, BatchStat)
    for var_type in (nnx.Param, nnx.BatchStat):
        state = nnx.state(model, var_type)
        replicated_state = replicate_state(state, mesh)
        nnx.update(model, replicated_state)

    # Replicate any raw JAX arrays stored in `model.metadata` (e.g.
    # wave-environment grids placed on a single device by
    # set_wave_environment).
    replicated = NamedSharding(mesh, PartitionSpec())
    if hasattr(model, "metadata") and isinstance(model.metadata, dict):
        for key, value in model.metadata.items():
            if isinstance(value, jax.Array):
                model.metadata[key] = jax.device_put(jnp.asarray(value), replicated)

    return model


# ---------------------------------------------------------------------------
# Gather helpers
# ---------------------------------------------------------------------------


def gather_to_host(value: Any) -> Any:
    """Transfer a (possibly sharded) pytree to host as numpy arrays."""

    def _to_host(leaf: Any) -> Any:
        if isinstance(leaf, jax.Array):
            return np.asarray(jax.device_get(leaf))
        return leaf

    return jtu.tree_map(_to_host, value)


# ---------------------------------------------------------------------------
# Mesh shape parsing
# ---------------------------------------------------------------------------


def parse_mesh_shape(spec: str) -> tuple[int, ...]:
    """Parse a comma-separated string into a mesh shape tuple.

    Examples: ``"4"`` → ``(4,)``, ``"2,2"`` → ``(2, 2)``.
    """
    parts = [int(s.strip()) for s in spec.split(",") if s.strip()]
    if not parts:
        raise ValueError(f"Invalid mesh shape spec: {spec!r}")
    return tuple(parts)


def default_axis_names(mesh_shape: tuple[int, ...]) -> tuple[str, ...]:
    """Derive default axis names from mesh rank.

    * 1D → ``("data",)``
    * 2D → ``("data", "spatial")``
    * 3D → ``("data", "lon", "lat")``
    """
    rank = len(mesh_shape)
    if rank == 1:
        return ("data",)
    if rank == 2:
        return ("data", "spatial")
    if rank == 3:
        return ("data", "lon", "lat")
    raise ValueError(f"Unsupported mesh rank {rank}; provide axis names explicitly")


# ---------------------------------------------------------------------------
# Convenience: end-to-end mesh + shardings from CLI args
# ---------------------------------------------------------------------------


def setup_distributed(
    mesh_shape_str: str,
    axis_names_str: str | None = None,
) -> tuple[Mesh, dict[str, Any]]:
    """One-shot helper: parse CLI args → create mesh → derive shardings.

    Parameters
    ----------
    mesh_shape_str:
        Comma-separated device counts, e.g. ``"4"`` or ``"2,2"``.
    axis_names_str:
        Comma-separated axis names.  Omit to use defaults.

    Returns
    -------
    (mesh, shardings)
    """
    mesh_shape = parse_mesh_shape(mesh_shape_str)
    if axis_names_str:
        axis_names = tuple(s.strip() for s in axis_names_str.split(","))
    else:
        axis_names = default_axis_names(mesh_shape)

    mesh = create_device_mesh(mesh_shape, axis_names)
    shardings = get_shardings(mesh)

    logger.info(
        "Distributed setup: mesh_shape=%s, axis_names=%s, devices=%d",
        mesh_shape, axis_names, len(jax.devices()),
    )
    return mesh, shardings


# ---------------------------------------------------------------------------
# E2E step-level shardings
# ---------------------------------------------------------------------------


def build_step_shardings(mesh: Mesh) -> dict[str, NamedSharding]:
    """Build :class:`NamedSharding` objects for per-step E2E arrays.

    After squeezing the time dimension, E2E step tensors are:

    * spectra / target: ``[B, Nlon, Nlat, D, F]``  (5-D)
    * forcing:          ``[B, Nlon, Nlat, C]``     (4-D)
    * bathy:            ``[B, Nlon, Nlat]``        (3-D)
    * mask:             ``[B, 1, Nlon, Nlat, 1]``  (5-D, kept as-is)

    E2E streaming inference uses ``B=1`` in practice, so these shardings avoid
    partitioning the batch dimension and instead shard only spatial axes.

    Returns a dict with keys ``"spectra"``, ``"forcing"``, ``"bathy"``,
    ``"mask"``.
    """
    if len(mesh.axis_names) == 1:
        data = mesh.axis_names[0]
        return {
            "spectra": NamedSharding(mesh, PartitionSpec(None, data, None, None, None)),
            "forcing": NamedSharding(mesh, PartitionSpec(None, data, None, None)),
            "bathy": NamedSharding(mesh, PartitionSpec(None, data, None)),
            "mask": NamedSharding(mesh, PartitionSpec(None, None, data, None, None)),
        }
    elif len(mesh.axis_names) == 2:
        _, spatial = mesh.axis_names
        return {
            "spectra": NamedSharding(mesh, PartitionSpec(None, spatial, None, None, None)),
            "forcing": NamedSharding(mesh, PartitionSpec(None, spatial, None, None)),
            "bathy": NamedSharding(mesh, PartitionSpec(None, spatial, None)),
            "mask": NamedSharding(mesh, PartitionSpec(None, None, spatial, None, None)),
        }
    elif len(mesh.axis_names) == 3:
        _, lon_ax, lat_ax = mesh.axis_names
        return {
            "spectra": NamedSharding(mesh, PartitionSpec(None, lon_ax, lat_ax, None, None)),
            "forcing": NamedSharding(mesh, PartitionSpec(None, lon_ax, lat_ax, None)),
            "bathy": NamedSharding(mesh, PartitionSpec(None, lon_ax, lat_ax)),
            "mask": NamedSharding(mesh, PartitionSpec(None, None, lon_ax, lat_ax, None)),
        }
    else:
        raise ValueError(f"Unsupported mesh rank {len(mesh.axis_names)}")
