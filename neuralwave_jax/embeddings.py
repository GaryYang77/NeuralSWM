# -*- coding: utf-8 -*-
"""Pure JAX feature generators for G2B embeddings migration."""

from __future__ import annotations

from functools import partial
from typing import Callable, Dict, Optional

import gin
import jax
import jax.numpy as jnp

from neuralwave_jax.typing import EmbeddingOutput, EnvironmentDataDict, MetadataDict, StationSpectra


def _as_spatial_5d(array: jnp.ndarray) -> jnp.ndarray:
    if array.ndim == 5:
        return array
    if array.ndim == 4:
        return array[..., None]
    if array.ndim == 3:
        return array[..., None, None]
    raise ValueError(f"Expected 3D/4D/5D spatial array, got shape {array.shape}")


def _as_spatial_3d(array: jnp.ndarray) -> jnp.ndarray:
    if array.ndim == 3:
        return array
    if array.ndim == 4:
        return jnp.squeeze(array, axis=-1)
    if array.ndim == 5:
        return jnp.squeeze(jnp.squeeze(array, axis=-1), axis=-1)
    raise ValueError(f"Expected 3D/4D/5D spatial array, got shape {array.shape}")


def _infer_num_spatial_points(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
) -> int:
    if spectra_points is not None:
        return int(spectra_points.shape[0])

    for key in ("wind_u", "wind_v", "bathymetry", "depth"):
        value = environdata.get(key)
        if value is not None:
            spatial = _as_spatial_3d(jnp.asarray(value))
            return int(spatial.shape[0] * spatial.shape[1] * spatial.shape[2])

    raise ValueError("Unable to infer the number of spatial points from inputs")


def _reshape_feature_map(array: jnp.ndarray, channels: int, height: int, width: int) -> EmbeddingOutput:
    return jnp.reshape(array, (-1, channels, height, width))


def _theta_radians(metadata: MetadataDict) -> jnp.ndarray:
    theta = jnp.asarray(metadata["theta"])
    pi = jnp.asarray(jnp.pi, dtype=theta.dtype)
    one_eighty = jnp.asarray(180.0, dtype=theta.dtype)
    three_sixty = jnp.asarray(360.0, dtype=theta.dtype)
    theta_reg = theta * one_eighty / pi
    return ((one_eighty - theta_reg) % three_sixty) * pi / one_eighty


def _torch_repeat(array: jnp.ndarray, repeats: tuple[int, ...]) -> jnp.ndarray:
    array = jnp.asarray(array)
    if len(repeats) > array.ndim:
        array = jnp.reshape(array, (1,) * (len(repeats) - array.ndim) + array.shape)
    return jnp.tile(array, repeats)


def _pad_mode(mode: str) -> str:
    if mode == "circular":
        return "wrap"
    if mode == "replicate":
        return "edge"
    raise ValueError(f"Unsupported padding mode: {mode}")


def _get_stencils(
    tensor: jnp.ndarray,
    target_dim: int,
    *,
    pad_left: int = 2,
    pad_right: int = 1,
    mode: str = "circular",
):
    tensor = jnp.asarray(tensor)
    if target_dim < 0:
        target_dim = tensor.ndim + target_dim

    pad_width = [(0, 0)] * tensor.ndim
    pad_width[target_dim] = (pad_left, pad_right)
    padded = jnp.pad(tensor, pad_width, mode=_pad_mode(mode))
    original_size = tensor.shape[target_dim]
    return tuple(
        jax.lax.slice_in_dim(
            padded,
            start_index=offset,
            limit_index=offset + original_size,
            axis=target_dim,
        )
        for offset in range(pad_left + pad_right + 1)
    )


def _depth_gradients(environdata: EnvironmentDataDict, metadata: MetadataDict) -> tuple[jnp.ndarray, jnp.ndarray]:
    depth = _as_spatial_5d(jnp.asarray(environdata["bathymetry"]))
    depth_3d = _as_spatial_3d(depth)

    depthx_3d = jnp.pad(depth_3d, ((0, 0), (1, 1), (0, 0)), mode="wrap")
    depthy_3d = jnp.pad(depth_3d, ((0, 0), (0, 0), (1, 1)), mode="edge")

    depthx = depthx_3d[..., None, None]
    depthy = depthy_3d[..., None, None]

    dlon = jnp.asarray(metadata["Dlon"])
    dlat = jnp.asarray(metadata["Dlat"])

    dddx = 0.5 * ((depthx[:, 2:, ...] - depthx[:, 1:-1, ...]) + (depthx[:, 1:-1, ...] - depthx[:, :-2, ...])) / dlon
    dddy = 0.5 * ((depthy[:, :, 2:, ...] - depthy[:, :, 1:-1, ...]) + (depthy[:, :, 1:-1, ...] - depthy[:, :, :-2, ...])) / dlat
    return dddx, dddy


def const_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 1.0,
) -> EmbeddingOutput:
    del metadata, scale_factor
    if num_spatial_points is None:
        num_spatial_points = _infer_num_spatial_points(spectra_points, environdata)
    return jnp.ones((num_spatial_points, 1, spec_shape[0], spec_shape[1]), dtype=jnp.float32)


def base_wind_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 1.0,
) -> EmbeddingOutput:
    del metadata, num_spatial_points, scale_factor
    wind_u = _as_spatial_5d(jnp.asarray(environdata["wind_u"]))
    wind_v = _as_spatial_5d(jnp.asarray(environdata["wind_v"]))
    weights_u = jnp.broadcast_to(wind_u, (*wind_u.shape[:3], spec_shape[0], spec_shape[1]))
    weights_v = jnp.broadcast_to(wind_v, (*wind_v.shape[:3], spec_shape[0], spec_shape[1]))
    return jnp.concatenate(
        [
            _reshape_feature_map(weights_u, 1, spec_shape[0], spec_shape[1]),
            _reshape_feature_map(weights_v, 1, spec_shape[0], spec_shape[1]),
        ],
        axis=1,
    )


def base_bathy_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 100.0,
) -> EmbeddingOutput:
    del metadata, num_spatial_points
    bathy = _as_spatial_5d(jnp.asarray(environdata["bathymetry"]))
    weights = jnp.broadcast_to(bathy, (*bathy.shape[:3], spec_shape[0], spec_shape[1]))
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def wind_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 20.0,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    theta_rad = _theta_radians(metadata)
    wind_u = _as_spatial_5d(jnp.asarray(environdata["wind_u"]))
    wind_v = _as_spatial_5d(jnp.asarray(environdata["wind_v"]))
    u_proj = wind_u * jnp.sin(theta_rad) + wind_v * jnp.cos(theta_rad)
    weights = u_proj * jnp.asarray(metadata["Cg"])
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def new_wind_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 0.5,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    theta_rad = _theta_radians(metadata)
    wind_u = _as_spatial_5d(jnp.asarray(environdata["wind_u"]))
    wind_v = _as_spatial_5d(jnp.asarray(environdata["wind_v"]))
    u_proj = wind_u * jnp.sin(theta_rad) + wind_v * jnp.cos(theta_rad)
    weights = u_proj / jnp.asarray(metadata["Cg"])
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def sdn_embeddings(
    spectra_points: StationSpectra,
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 20.0,
) -> EmbeddingOutput:
    del num_spatial_points
    dddx, dddy = _depth_gradients(environdata, metadata)
    theta_rad = _theta_radians(metadata)
    bathy_proj = dddx * jnp.sin(theta_rad) + dddy * jnp.cos(theta_rad)
    dfreq = jnp.reshape(jnp.asarray(metadata["DFreq"]), (1, 1, 1, 1, -1))
    weights = _reshape_feature_map(bathy_proj * dfreq, 1, spec_shape[0], spec_shape[1])
    return (weights * jnp.asarray(spectra_points)) / scale_factor


def sdn_embeddings2(
    spectra_points: StationSpectra,
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 20.0,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    dddx, dddy = _depth_gradients(environdata, metadata)
    theta_rad = _theta_radians(metadata)
    bathy_proj = dddx * jnp.sin(theta_rad) + dddy * jnp.cos(theta_rad)
    dfreq = jnp.reshape(jnp.asarray(metadata["DFreq"]), (1, 1, 1, 1, -1))
    weights = bathy_proj * dfreq
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def ww_inter_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 1.0,
) -> EmbeddingOutput:
    del spectra_points, environdata, num_spatial_points
    wave_num = jnp.asarray(metadata["wavenum"])
    wave_num = jnp.broadcast_to(wave_num, (*wave_num.shape[:3], spec_shape[0], wave_num.shape[-1]))
    wave_freq = jnp.broadcast_to(jnp.asarray(metadata["freq"]), wave_num.shape)
    weights = wave_num + wave_freq
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def neighbor_land_embeddings(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 1.0,
) -> EmbeddingOutput:
    del spectra_points, metadata, num_spatial_points
    depth = environdata.get("depth")
    if depth is None:
        depth = environdata["bathymetry"]
    land_mask = _as_spatial_5d(jnp.asarray(depth)) > 0
    lm_im1, lm_i, lm_ip1 = _get_stencils(land_mask.astype(jnp.float32), 1, pad_left=1, pad_right=1, mode="replicate")
    neighbor_land_mask_x = (lm_i == 0).astype(jnp.float32) + (lm_im1 == 0).astype(jnp.float32) + (lm_ip1 == 0).astype(jnp.float32)
    lm_im1, lm_i, lm_ip1 = _get_stencils(land_mask.astype(jnp.float32), 2, pad_left=1, pad_right=1, mode="replicate")
    neighbor_land_mask_y = (lm_i == 0).astype(jnp.float32) + (lm_im1 == 0).astype(jnp.float32) + (lm_ip1 == 0).astype(jnp.float32)
    neighbor_land_mask = neighbor_land_mask_x + neighbor_land_mask_y
    neighbor_land_mask = jnp.where(land_mask, neighbor_land_mask, -jnp.ones_like(neighbor_land_mask))
    weights = jnp.broadcast_to(neighbor_land_mask, (*neighbor_land_mask.shape[:3], spec_shape[0], spec_shape[1]))
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def wind_embeddings_vec(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 1.0,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    theta_rad = _theta_radians(metadata)
    wind_u = _as_spatial_5d(jnp.asarray(environdata["wind_u"]))
    wind_v = _as_spatial_5d(jnp.asarray(environdata["wind_v"]))
    u_proj = wind_u * jnp.sin(theta_rad) + wind_v * jnp.cos(theta_rad)
    return _reshape_feature_map(u_proj / scale_factor, 1, spec_shape[0], 1)


def sdn_embeddings_vec(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 10000.0,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    dddx, dddy = _depth_gradients(environdata, metadata)
    theta_rad = _theta_radians(metadata)
    bathy_proj = dddx * jnp.sin(theta_rad) + dddy * jnp.cos(theta_rad)
    return _reshape_feature_map(bathy_proj / scale_factor, 1, spec_shape[0], 1)


def wind_embeddings_vec2(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 1.0,
) -> EmbeddingOutput:
    del spectra_points, metadata, num_spatial_points, spec_shape
    wind_u = jnp.asarray(environdata["wind_u"])[..., None]
    wind_v = jnp.asarray(environdata["wind_v"])[..., None]
    weights = jnp.stack([wind_u, wind_v], axis=-1)[..., None] / scale_factor
    return jnp.reshape(weights, (-1, 1, 2, 1))


def sdn_embeddings_vec2(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 500.0,
) -> EmbeddingOutput:
    del spectra_points, metadata, num_spatial_points, spec_shape
    depth = _as_spatial_5d(jnp.asarray(environdata["bathymetry"]))
    return jnp.reshape(depth / scale_factor, (-1, 1, 1, 1))


def wind_embeddings_no_cg(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 20.0,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    theta_rad = _theta_radians(metadata)
    wind_u = _as_spatial_5d(jnp.asarray(environdata["wind_u"]))
    wind_v = _as_spatial_5d(jnp.asarray(environdata["wind_v"]))
    u_proj = wind_u * jnp.sin(theta_rad) + wind_v * jnp.cos(theta_rad)
    weights = u_proj * jnp.ones_like(jnp.asarray(metadata["Cg"]))
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def sdn_embeddings_only_depth(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: Optional[MetadataDict] = None,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 10000.0,
) -> EmbeddingOutput:
    del spectra_points, metadata, num_spatial_points
    depth = jnp.asarray(environdata["bathymetry"])
    depth_3d = _as_spatial_3d(depth)
    weights = _torch_repeat(depth_3d, (1, 1, 1, spec_shape[0], spec_shape[1]))
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


def wind_embeddings_no_cg_square(
    spectra_points: Optional[StationSpectra],
    environdata: EnvironmentDataDict,
    metadata: MetadataDict,
    num_spatial_points: Optional[int] = None,
    *,
    spec_shape: tuple[int, int] = (24, 30),
    scale_factor: float = 10.0,
) -> EmbeddingOutput:
    del spectra_points, num_spatial_points
    theta_rad = _theta_radians(metadata)
    wind_u = _as_spatial_5d(jnp.asarray(environdata["wind_u"]))
    wind_v = _as_spatial_5d(jnp.asarray(environdata["wind_v"]))
    u_proj = wind_u * jnp.sin(theta_rad) + wind_v * jnp.cos(theta_rad)
    weights = u_proj * jnp.ones_like(jnp.asarray(metadata["Cg"])) * jnp.abs(u_proj)
    return _reshape_feature_map(weights / scale_factor, 1, spec_shape[0], spec_shape[1])


FEATURE_GENERATOR_FUNCTIONS: Dict[str, Callable[..., EmbeddingOutput]] = {
    "ConstEmbeddings": const_embeddings,
    "BaseWindEmbeddings": base_wind_embeddings,
    "BaseBathyEmbeddings": base_bathy_embeddings,
    "WindEmbeddings": wind_embeddings,
    "NewWindEmbeddings": new_wind_embeddings,
    "SdnEmbeddings": sdn_embeddings,
    "SdnEmbeddings2": sdn_embeddings2,
    "WwInterEmbeddings": ww_inter_embeddings,
    "NeighborLandEmbeddings": neighbor_land_embeddings,
    "NeighborLandEmbeddings2": neighbor_land_embeddings,
    "WindEmbeddings_Vec": wind_embeddings_vec,
    "SdnEmbeddings_Vec": sdn_embeddings_vec,
    "WindEmbeddings_Vec2": wind_embeddings_vec2,
    "SdnEmbeddings_Vec2": sdn_embeddings_vec2,
    "WindEmbeddings_noCg": wind_embeddings_no_cg,
    "SdnEmbeddings_OnlyDepth": sdn_embeddings_only_depth,
    "WindEmbeddings_noCg_Square": wind_embeddings_no_cg_square,
}


def _factory(function_name: str, *, spec_shape: tuple[int, int], scale_factor: float) -> Callable[..., EmbeddingOutput]:
    return partial(FEATURE_GENERATOR_FUNCTIONS[function_name], spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def ConstEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("ConstEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def BaseWindEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("BaseWindEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def BaseBathyEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 100.0):
    return _factory("BaseBathyEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register("JaxWindEmbeddings")
def WindEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 20.0):
    return _factory("WindEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def NewWindEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 0.5):
    return _factory("NewWindEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def SdnEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 20.0):
    return _factory("SdnEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register("JaxSdnEmbeddings2")
def SdnEmbeddings2(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 20.0):
    return _factory("SdnEmbeddings2", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register("JaxWwInterEmbeddings")
def WwInterEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("WwInterEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def NeighborLandEmbeddings(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("NeighborLandEmbeddings", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def NeighborLandEmbeddings2(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("NeighborLandEmbeddings2", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def WindEmbeddings_Vec(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("WindEmbeddings_Vec", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def SdnEmbeddings_Vec(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 10000.0):
    return _factory("SdnEmbeddings_Vec", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def WindEmbeddings_Vec2(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 1.0):
    return _factory("WindEmbeddings_Vec2", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def SdnEmbeddings_Vec2(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 500.0):
    return _factory("SdnEmbeddings_Vec2", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def WindEmbeddings_noCg(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 20.0):
    return _factory("WindEmbeddings_noCg", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def SdnEmbeddings_OnlyDepth(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 10000.0):
    return _factory("SdnEmbeddings_OnlyDepth", spec_shape=spec_shape, scale_factor=scale_factor)


@gin.register
def WindEmbeddings_noCg_Square(spec_shape: tuple[int, int] = (24, 30), scale_factor: float = 10.0):
    return _factory("WindEmbeddings_noCg_Square", spec_shape=spec_shape, scale_factor=scale_factor)


FEATURE_GENERATOR_FACTORIES: Dict[str, Callable[..., Callable[..., EmbeddingOutput]]] = {
    "ConstEmbeddings": ConstEmbeddings,
    "BaseWindEmbeddings": BaseWindEmbeddings,
    "BaseBathyEmbeddings": BaseBathyEmbeddings,
    "WindEmbeddings": WindEmbeddings,
    "NewWindEmbeddings": NewWindEmbeddings,
    "SdnEmbeddings": SdnEmbeddings,
    "SdnEmbeddings2": SdnEmbeddings2,
    "WwInterEmbeddings": WwInterEmbeddings,
    "NeighborLandEmbeddings": NeighborLandEmbeddings,
    "NeighborLandEmbeddings2": NeighborLandEmbeddings2,
    "WindEmbeddings_Vec": WindEmbeddings_Vec,
    "SdnEmbeddings_Vec": SdnEmbeddings_Vec,
    "WindEmbeddings_Vec2": WindEmbeddings_Vec2,
    "SdnEmbeddings_Vec2": SdnEmbeddings_Vec2,
    "WindEmbeddings_noCg": WindEmbeddings_noCg,
    "SdnEmbeddings_OnlyDepth": SdnEmbeddings_OnlyDepth,
    "WindEmbeddings_noCg_Square": WindEmbeddings_noCg_Square,
}

FEATURE_GENERATOR_NAMES = tuple(FEATURE_GENERATOR_FACTORIES.keys())


def create_feature_generator(name: str, **kwargs) -> Callable[..., EmbeddingOutput]:
    if name not in FEATURE_GENERATOR_FACTORIES:
        raise KeyError(f"Unknown feature generator: {name}")
    return FEATURE_GENERATOR_FACTORIES[name](**kwargs)


__all__ = [
    "FEATURE_GENERATOR_FACTORIES",
    "FEATURE_GENERATOR_FUNCTIONS",
    "FEATURE_GENERATOR_NAMES",
    "create_feature_generator",
    "const_embeddings",
    "base_wind_embeddings",
    "base_bathy_embeddings",
    "wind_embeddings",
    "new_wind_embeddings",
    "sdn_embeddings",
    "sdn_embeddings2",
    "ww_inter_embeddings",
    "neighbor_land_embeddings",
    "wind_embeddings_vec",
    "sdn_embeddings_vec",
    "wind_embeddings_vec2",
    "sdn_embeddings_vec2",
    "wind_embeddings_no_cg",
    "sdn_embeddings_only_depth",
    "wind_embeddings_no_cg_square",
    "ConstEmbeddings",
    "BaseWindEmbeddings",
    "BaseBathyEmbeddings",
    "WindEmbeddings",
    "NewWindEmbeddings",
    "SdnEmbeddings",
    "SdnEmbeddings2",
    "WwInterEmbeddings",
    "NeighborLandEmbeddings",
    "NeighborLandEmbeddings2",
    "WindEmbeddings_Vec",
    "SdnEmbeddings_Vec",
    "WindEmbeddings_Vec2",
    "SdnEmbeddings_Vec2",
    "WindEmbeddings_noCg",
    "SdnEmbeddings_OnlyDepth",
    "WindEmbeddings_noCg_Square",
]