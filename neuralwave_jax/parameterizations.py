# -*- coding: utf-8 -*-
"""Neural source-term parameterizations for NeuralSWM."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Optional

import gin
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from neuralwave_jax.mappers import BaseSpatialMapper, BaseSpecMapper
from neuralwave_jax.transforms import BaseDeTransform, BaseEnTransform
from networks_jax.conversion import _load_layernorm, _load_linear, convert_torch_to_jax
from networks_jax.unet import UNet


def _as_array(value):
    if value is None:
        return None
    if isinstance(value, jax.Array):
        return value
    if isinstance(value, np.ndarray):
        return jnp.asarray(value)
    if isinstance(value, np.generic):
        return jnp.asarray(np.asarray(value))
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "is_contiguous") and callable(value.is_contiguous) and not value.is_contiguous():
        value = value.contiguous()
    # Prefer DLPack to keep accelerator tensors off the host when interoping from PyTorch.
    if hasattr(value, "__dlpack__") and hasattr(value, "__dlpack_device__"):
        try:
            return jax.dlpack.from_dlpack(value)
        except (TypeError, ValueError, RuntimeError, BufferError):
            pass
    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    return jnp.asarray(value)



def _mask_to_bool(mask, spatial_shape: tuple[int, int, int]) -> jnp.ndarray:
    if mask is None:
        return jnp.ones(spatial_shape, dtype=bool)
    mask = _as_array(mask)
    if mask.ndim == 5:
        mask = jnp.squeeze(jnp.squeeze(mask, axis=-1), axis=-1)
    elif mask.ndim == 4:
        mask = jnp.squeeze(mask, axis=-1)
    if mask.ndim != 3:
        raise ValueError(f"Expected mask with 3/4/5 dims, got shape {mask.shape}")
    return mask > 0


def _flatten_channels(feature_map: jnp.ndarray) -> jnp.ndarray:
    return jnp.reshape(feature_map, (feature_map.shape[0], -1))


def _resolve_feature_generators(feature_generators: Optional[Mapping[str, Callable[..., jnp.ndarray]]]):
    return dict(feature_generators or {})


def _resolve_input_norm(environdata: Optional[Mapping[str, Any]]):
    if environdata is None:
        return None
    input_norm = environdata.get("input_norm")
    if input_norm is None:
        return None
    return {key: _as_array(value) if key in {"min", "scale"} else value for key, value in input_norm.items()}


def _build_sample_mask(mask, rng_key, spatial_shape: tuple[int, int, int], sample_ratio: float, min_samples: int) -> jnp.ndarray:
    valid_mask = jnp.reshape(_mask_to_bool(mask, spatial_shape), (-1,))
    total_points = valid_mask.shape[0]
    valid_count = jnp.sum(valid_mask.astype(jnp.int32))
    sample_count = jnp.maximum(
        jnp.asarray(min_samples, dtype=jnp.int32),
        jnp.floor(valid_count.astype(jnp.float32) * sample_ratio).astype(jnp.int32),
    )
    sample_count = jnp.minimum(sample_count, valid_count)

    perm = jax.random.permutation(rng_key, total_points)
    valid_perm = valid_mask[perm]
    sampled_perm = valid_perm & (jnp.cumsum(valid_perm.astype(jnp.int32)) <= sample_count)
    return jnp.zeros_like(valid_mask).at[perm].set(sampled_perm)


def _ensure_minmax_scale(min_vals: jnp.ndarray, max_vals: jnp.ndarray) -> jnp.ndarray:
    global_max = jnp.maximum(jnp.max(max_vals), jnp.asarray(1e-8, dtype=max_vals.dtype))
    scale = jnp.abs(max_vals - min_vals)
    return jnp.where(scale == 0, jnp.full_like(scale, global_max), scale)


def _ensure_scale_only(scale: jnp.ndarray) -> jnp.ndarray:
    return jnp.where(scale == 0, jnp.full_like(scale, 10.0), scale)


def _compute_metadata_for_batch(model, environdata: Mapping[str, Any]):
    metadata = dict(model.metadata)
    freq = _as_array(metadata.get("freq"))
    depth = _as_array(environdata["depth"])[..., None, None]
    wavenum = model.wavenum_solver(freq=freq, depth=depth, metadata=metadata)
    group_velocity = model.group_velocity_calculator(freq=freq, wavenum=wavenum, depth=depth)
    metadata.update({"wavenum": wavenum, "Cg": group_velocity})
    return metadata


def _batch_to_jax_sample(batch, model):
    spec_ini, forcings, bathy, _spec_label, mask, _sparse_mask, _ = batch
    spec_ini = _as_array(spec_ini)
    forcings = _as_array(forcings)
    bathy = _as_array(bathy)
    mask = _as_array(mask)

    spec_ini = jnp.squeeze(spec_ini, axis=1)
    bathy_step0 = jnp.squeeze(bathy[:, 0], axis=-1)
    forc_step0 = forcings[:, 0]
    mask_in = jnp.squeeze(jnp.squeeze(mask, axis=-1), axis=1)
    spec_ini = jnp.nan_to_num(spec_ini)

    environ = {
        "depth": bathy_step0,
        "bathymetry": forc_step0[:, :, :, 0],
        "wind_u": forc_step0[:, :, :, 1],
        "wind_v": forc_step0[:, :, :, 2],
    }
    metadata = _compute_metadata_for_batch(model, environ)
    return spec_ini, environ, metadata, mask_in


@gin.register("JaxBaseParameterization")
class BaseParameterization(nnx.Module):
    def __init__(self):
        pass

    def __call__(self, spectra, environdata=None, metadata=None, mask=None):
        del environdata, metadata, mask
        return jnp.zeros_like(jnp.asarray(spectra))

    def compute_input_norm(self, train_loader, model=None, device=None):
        del train_loader, model, device
        return NotImplemented


class _SourceTermMLP(nnx.Module):
    def __init__(self, in_channels: int, out_channels: int, *, rngs: nnx.Rngs):
        self.linear0 = nnx.Linear(in_channels, 128, rngs=rngs)
        self.norm0 = nnx.LayerNorm(num_features=128, epsilon=1e-5, rngs=rngs)
        self.linear1 = nnx.Linear(128, 256, rngs=rngs)
        self.norm1 = nnx.LayerNorm(num_features=256, epsilon=1e-5, rngs=rngs)
        self.linear2 = nnx.Linear(256, 256, rngs=rngs)
        self.norm2 = nnx.LayerNorm(num_features=256, epsilon=1e-5, rngs=rngs)
        self.linear3 = nnx.Linear(256, out_channels, rngs=rngs)

    def __call__(self, x):
        x = nnx.relu(self.norm0(self.linear0(x)))
        x = nnx.relu(self.norm1(self.linear1(x)))
        x = nnx.relu(self.norm2(self.linear2(x)))
        return self.linear3(x)


@gin.register("JaxMLPParameterization")
class MLPParameterization(BaseParameterization):
    def __init__(
        self,
        spectra_entransform: BaseEnTransform = gin.REQUIRED,
        spectra_detransform: BaseDeTransform = gin.REQUIRED,
        spectra_mapper: BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Mapping[str, Callable[..., jnp.ndarray]]] = gin.REQUIRED,
        mlp_input_dim: int = gin.REQUIRED,
        spec_shape: tuple[int, int] = (24, 30),
        mlp: Optional[_SourceTermMLP] = None,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        rngs = nnx.Rngs(0) if rngs is None else rngs
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.feature_generators = _resolve_feature_generators(feature_generators)
        self.mlp_input_dim = mlp_input_dim
        self.spec_shape = spec_shape
        self.mlp = mlp if mlp is not None else _SourceTermMLP(mlp_input_dim, spec_shape[0] * spec_shape[1], rngs=rngs)

    def _apply_input_norm(self, combined_features: jnp.ndarray, input_norm: Optional[Mapping[str, Any]]) -> jnp.ndarray:
        if input_norm is None:
            return combined_features

        scale = input_norm.get("scale")
        if scale is None:
            raise ValueError("input_norm must contain scale")
        scale = _as_array(scale)
        if scale.size != self.mlp_input_dim:
            raise ValueError(f"Input norm dim mismatch: expected {self.mlp_input_dim}, got {scale.size}")

        mode = input_norm.get("mode", "scale")
        if mode == "minmax":
            min_vals = _as_array(input_norm.get("min"))
            if min_vals is None:
                raise ValueError("input_norm mode='minmax' requires min")
            global_max = jnp.maximum(jnp.max(scale), jnp.asarray(1e-8, dtype=scale.dtype))
            scale_safe = jnp.where(scale == 0, jnp.full_like(scale, global_max), scale)
            return (combined_features - min_vals) / scale_safe

        return combined_features / _ensure_scale_only(scale)

    def build_combined_features(self, spectra, environdata=None, metadata=None, mask=None) -> jnp.ndarray:
        spectra_masked = self.spectra_entransform(spectra, mask=mask)
        spectra_mapped = self.spectra_mapper(spectra_masked, environdata)
        batch_size, height, width, depth, freq = spectra_mapped.shape

        if self.feature_generators:
            num_spatial_points = batch_size * height * width
            spectra_points = jnp.reshape(spectra_mapped, (num_spatial_points, 1, depth, freq))
            flattened_channels = [_flatten_channels(spectra_points)]
            for generator in self.feature_generators.values():
                feature_map = generator(spectra_points, environdata, metadata, num_spatial_points)
                flattened_channels.append(_flatten_channels(feature_map))
            combined_features = jnp.concatenate(flattened_channels, axis=1)
        else:
            wind_u = _as_array(environdata["wind_u"])
            wind_v = _as_array(environdata["wind_v"])
            bathy = _as_array(environdata["bathymetry"])
            spectra_flat = jnp.reshape(spectra_mapped, (batch_size * height * width, depth * freq))
            env_features_flat = jnp.stack(
                [
                    jnp.reshape(wind_u, (batch_size * height * width,)),
                    jnp.reshape(wind_v, (batch_size * height * width,)),
                    jnp.reshape(bathy, (batch_size * height * width,)),
                ],
                axis=-1,
            )
            combined_features = jnp.concatenate([env_features_flat, spectra_flat * 0.01], axis=-1)

        if combined_features.shape[1] != self.mlp_input_dim:
            raise ValueError(
                f"MLP input dim mismatch: expected {self.mlp_input_dim}, got {combined_features.shape[1]}"
            )
        return combined_features

    def __call__(self, spectra, environdata=None, metadata=None, mask=None):
        spectra = _as_array(spectra)
        batch_size, height, width, depth, freq = spectra.shape
        combined_features = self.build_combined_features(spectra, environdata, metadata, mask)
        combined_features = self._apply_input_norm(combined_features, _resolve_input_norm(environdata))
        stot_flat = self.mlp(combined_features)
        stot = jnp.reshape(stot_flat, (batch_size, height, width, depth, freq))
        stot = self.spatial_mapper(stot, environdata=environdata, mask=mask)
        return self.spectra_detransform(stot, mask=mask) * 0.001

    def compute_input_norm(self, train_loader, model=None, device=None):
        del device
        if model is None:
            raise ValueError("model is required to compute input normalization")

        min_vals = None
        max_vals = None

        for batch in train_loader:
            spec_ini, environ, metadata, mask = _batch_to_jax_sample(batch, model)
            feats = self.build_combined_features(spec_ini, environ, metadata, mask)
            feats = jnp.reshape(feats, (-1, self.mlp_input_dim)).astype(jnp.float32)
            batch_min = jnp.min(feats, axis=0)
            batch_max = jnp.max(feats, axis=0)
            min_vals = batch_min if min_vals is None else jnp.minimum(min_vals, batch_min)
            max_vals = batch_max if max_vals is None else jnp.maximum(max_vals, batch_max)

        if min_vals is None or max_vals is None:
            raise ValueError("train_loader is empty")

        scale = _ensure_minmax_scale(min_vals, max_vals)
        return min_vals.astype(jnp.float32), scale.astype(jnp.float32), "minmax"


@gin.register("JaxSamplingMLPParameterization")
class SamplingMLPParameterization(MLPParameterization):
    def __init__(
        self,
        spectra_entransform: BaseEnTransform = gin.REQUIRED,
        spectra_detransform: BaseDeTransform = gin.REQUIRED,
        spectra_mapper: BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Mapping[str, Callable[..., jnp.ndarray]]] = gin.REQUIRED,
        mlp_input_dim: int = gin.REQUIRED,
        spec_shape: tuple[int, int] = (24, 30),
        mlp: Optional[_SourceTermMLP] = None,
        sample_ratio: Optional[float] = gin.REQUIRED,
        min_samples: Optional[int] = gin.REQUIRED,
        num_intra_batch_block: Optional[int] = None,
        default_rng_seed: int = 0,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        super().__init__(
            spectra_entransform=spectra_entransform,
            spectra_detransform=spectra_detransform,
            spectra_mapper=spectra_mapper,
            spatial_mapper=spatial_mapper,
            feature_generators=feature_generators,
            mlp_input_dim=mlp_input_dim,
            spec_shape=spec_shape,
            mlp=mlp,
            rngs=rngs,
        )
        self.sample_ratio = 0.2 if sample_ratio is None else sample_ratio
        self.min_samples = 1 if min_samples is None else min_samples
        self.num_intra_batch_block = num_intra_batch_block
        self.default_rng_seed = default_rng_seed

    def _run_mlp_blocked(self, inputs: jnp.ndarray) -> jnp.ndarray:
        if self.num_intra_batch_block is None or self.num_intra_batch_block <= 1:
            return self.mlp(inputs)

        total_points = inputs.shape[0]
        blocks = int(self.num_intra_batch_block)
        block_size = (total_points + blocks - 1) // blocks
        outputs = []
        for start in range(0, total_points, block_size):
            end = min(start + block_size, total_points)
            outputs.append(self.mlp(inputs[start:end]))
        return jnp.concatenate(outputs, axis=0)

    def build_sample_mask(self, mask, rng_key, spatial_shape: tuple[int, int, int]) -> jnp.ndarray:
        return _build_sample_mask(mask, rng_key, spatial_shape, self.sample_ratio, self.min_samples)

    def __call__(self, spectra, environdata=None, metadata=None, mask=None, *, rng_key=None):
        spectra = _as_array(spectra)
        batch_size, height, width, depth, freq = spectra.shape
        combined_features = self.build_combined_features(spectra, environdata, metadata, mask)
        combined_features = self._apply_input_norm(combined_features, _resolve_input_norm(environdata))

        if rng_key is None:
            rng_key = jax.random.key(self.default_rng_seed)

        full_output = self._run_mlp_blocked(combined_features)
        sample_mask = self.build_sample_mask(mask, rng_key, (batch_size, height, width))
        sample_mask = jnp.reshape(sample_mask, (-1, 1))
        stot_flat = jnp.where(sample_mask, full_output, jax.lax.stop_gradient(full_output))

        stot = jnp.reshape(stot_flat, (batch_size, height, width, depth, freq))
        stot = self.spatial_mapper(stot, environdata=environdata, mask=mask)
        return self.spectra_detransform(stot, mask=mask) * 0.001


@gin.register("JaxUNetParameterization")
class UNetParameterization(BaseParameterization):
    def __init__(
        self,
        spectra_entransform: BaseEnTransform = gin.REQUIRED,
        spectra_detransform: BaseDeTransform = gin.REQUIRED,
        spectra_mapper: BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Mapping[str, Callable[..., jnp.ndarray]]] = gin.REQUIRED,
        unet: UNet = gin.REQUIRED,
        spec_shape: tuple[int, int] = (24, 30),
        norm_feature: Optional[list[str]] = None,
        norm_mode: str = "minmax",
        use_running_average: bool = False,
    ):
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper
        self.feature_generators = _resolve_feature_generators(feature_generators)
        self.unet = unet
        self.spec_shape = spec_shape
        self.norm_feature = set(norm_feature or [])
        self.norm_mode = norm_mode
        self.use_running_average = use_running_average
        self._channel_names = ["spectra", *self.feature_generators.keys()]

    def _build_unet_input(self, spectra, environdata=None, metadata=None, mask=None) -> jnp.ndarray:
        spectra_masked = self.spectra_entransform(spectra, mask=mask)
        spectra_masked = self.spectra_mapper(spectra_masked, environdata)
        batch_size, height, width, depth, freq = spectra_masked.shape
        num_spatial_points = batch_size * height * width
        spectra_points = jnp.reshape(spectra_masked, (num_spatial_points, 1, depth, freq))

        input_channels = [spectra_points]
        for generator in self.feature_generators.values():
            input_channels.append(generator(spectra_points, environdata, metadata, num_spatial_points))
        return jnp.concatenate(input_channels, axis=1)

    def _apply_input_norm(self, unet_input: jnp.ndarray, input_norm: Optional[Mapping[str, Any]]) -> jnp.ndarray:
        if input_norm is None:
            return unet_input

        scale = _as_array(input_norm.get("scale"))
        features = list(input_norm.get("features", []))
        if scale is None or not features:
            return unet_input

        allowed_features = set(features) if not self.norm_feature else set(features).intersection(self.norm_feature)
        if not allowed_features:
            return unet_input

        feature_to_norm_idx = {name: index for index, name in enumerate(features)}
        normalized = unet_input
        mode = input_norm.get("mode", "scale")
        min_vals = _as_array(input_norm.get("min")) if mode == "minmax" else None
        global_max = jnp.maximum(jnp.max(scale), jnp.asarray(1e-8, dtype=scale.dtype))

        for channel_index, channel_name in enumerate(self._channel_names):
            if channel_name not in allowed_features or channel_name not in feature_to_norm_idx:
                continue
            norm_index = feature_to_norm_idx[channel_name]
            channel_scale = scale[norm_index]
            if mode == "minmax":
                channel_scale = jnp.where(channel_scale == 0, global_max, channel_scale)
                normalized = normalized.at[:, channel_index, :, :].set(
                    (normalized[:, channel_index, :, :] - min_vals[norm_index]) / channel_scale
                )
            else:
                channel_scale = jnp.where(channel_scale == 0, jnp.asarray(10.0, dtype=scale.dtype), channel_scale)
                normalized = normalized.at[:, channel_index, :, :].set(
                    normalized[:, channel_index, :, :] / channel_scale
                )
        return normalized

    def __call__(self, spectra, environdata=None, metadata=None, mask=None):
        spectra = _as_array(spectra)
        batch_size, height, width, depth, freq = spectra.shape
        unet_input = self._build_unet_input(spectra, environdata, metadata, mask)
        unet_input = self._apply_input_norm(unet_input, _resolve_input_norm(environdata))
        stot_image = self.unet(unet_input, use_running_average=self.use_running_average)
        stot = jnp.reshape(stot_image, (batch_size, height, width, depth, freq))
        stot = self.spatial_mapper(stot, environdata=environdata, mask=mask)
        return self.spectra_detransform(stot, mask=mask) * 0.001

    def compute_input_norm(self, train_loader, model=None, device=None):
        del device
        if model is None:
            raise ValueError("model is required to compute input normalization")

        channels_to_norm = []
        channel_indices = []
        for index, name in enumerate(self._channel_names):
            if name in self.norm_feature:
                channels_to_norm.append(name)
                channel_indices.append(index)

        if not channels_to_norm:
            return NotImplemented

        min_vals = None
        max_vals = None
        for batch in train_loader:
            spec_ini, environ, metadata, mask = _batch_to_jax_sample(batch, model)
            unet_input = self._build_unet_input(spec_ini, environ, metadata, mask).astype(jnp.float32)
            batch_mins = []
            batch_maxs = []
            for channel_index in channel_indices:
                channel_data = jnp.reshape(unet_input[:, channel_index, :, :], (-1,))
                batch_mins.append(jnp.min(channel_data))
                batch_maxs.append(jnp.max(channel_data))
            batch_min = jnp.stack(batch_mins)
            batch_max = jnp.stack(batch_maxs)
            min_vals = batch_min if min_vals is None else jnp.minimum(min_vals, batch_min)
            max_vals = batch_max if max_vals is None else jnp.maximum(max_vals, batch_max)

        if min_vals is None or max_vals is None:
            raise ValueError("train_loader is empty")

        if self.norm_mode == "minmax":
            scale = _ensure_minmax_scale(min_vals, max_vals)
        else:
            scale = _ensure_scale_only(jnp.abs(max_vals - min_vals))
        return min_vals.astype(jnp.float32), scale.astype(jnp.float32), self.norm_mode, channels_to_norm


@gin.register("JaxSamplingUNetParameterization")
class SamplingUNetParameterization(UNetParameterization):
    def __init__(
        self,
        spectra_entransform: BaseEnTransform = gin.REQUIRED,
        spectra_detransform: BaseDeTransform = gin.REQUIRED,
        spectra_mapper: BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: BaseSpatialMapper = gin.REQUIRED,
        feature_generators: Optional[Mapping[str, Callable[..., jnp.ndarray]]] = gin.REQUIRED,
        unet: UNet = gin.REQUIRED,
        spec_shape: tuple[int, int] = (24, 30),
        norm_feature: Optional[list[str]] = None,
        norm_mode: str = "minmax",
        use_running_average: bool = False,
        sample_ratio: Optional[float] = gin.REQUIRED,
        min_samples: Optional[int] = gin.REQUIRED,
        num_intra_batch_block: Optional[int] = None,
        default_rng_seed: int = 0,
    ):
        super().__init__(
            spectra_entransform=spectra_entransform,
            spectra_detransform=spectra_detransform,
            spectra_mapper=spectra_mapper,
            spatial_mapper=spatial_mapper,
            feature_generators=feature_generators,
            unet=unet,
            spec_shape=spec_shape,
            norm_feature=norm_feature,
            norm_mode=norm_mode,
            use_running_average=use_running_average,
        )
        self.sample_ratio = 0.2 if sample_ratio is None else sample_ratio
        self.min_samples = 1 if min_samples is None else min_samples
        self.num_intra_batch_block = num_intra_batch_block
        self.default_rng_seed = default_rng_seed

    def _run_unet_blocked(self, inputs: jnp.ndarray) -> jnp.ndarray:
        if self.num_intra_batch_block is None or self.num_intra_batch_block <= 1:
            return self.unet(inputs, use_running_average=self.use_running_average)

        total_points = inputs.shape[0]
        blocks = int(self.num_intra_batch_block)
        block_size = (total_points + blocks - 1) // blocks
        outputs = []
        for start in range(0, total_points, block_size):
            end = min(start + block_size, total_points)
            outputs.append(self.unet(inputs[start:end], use_running_average=self.use_running_average))
        return jnp.concatenate(outputs, axis=0)

    def build_sample_mask(self, mask, rng_key, spatial_shape: tuple[int, int, int]) -> jnp.ndarray:
        return _build_sample_mask(mask, rng_key, spatial_shape, self.sample_ratio, self.min_samples)

    def __call__(self, spectra, environdata=None, metadata=None, mask=None, *, rng_key=None):
        spectra = _as_array(spectra)
        batch_size, height, width, depth, freq = spectra.shape
        spatial_shape = (batch_size, height, width)
        unet_input = self._build_unet_input(spectra, environdata, metadata, mask)
        unet_input = self._apply_input_norm(unet_input, _resolve_input_norm(environdata))

        if rng_key is None:
            rng_key = jax.random.key(self.default_rng_seed)

        full_output = self._run_unet_blocked(unet_input)
        sample_mask = self.build_sample_mask(mask, rng_key, spatial_shape)
        sample_mask = jnp.reshape(sample_mask, (-1, 1, 1, 1))
        stot_points = jnp.where(sample_mask, full_output, jax.lax.stop_gradient(full_output))
        stot = jnp.reshape(stot_points, spatial_shape + (depth, freq))
        stot = self.spatial_mapper(stot, environdata=environdata, mask=mask)
        return self.spectra_detransform(stot, mask=mask) * 0.001


def convert_torch_parameterization_to_jax(torch_module, jax_module):
    if isinstance(jax_module, (MLPParameterization, SamplingMLPParameterization)):
        state_dict = torch_module.state_dict()
        _load_linear("mlp.0", state_dict, jax_module.mlp.linear0)
        _load_layernorm("mlp.1", state_dict, jax_module.mlp.norm0)
        _load_linear("mlp.3", state_dict, jax_module.mlp.linear1)
        _load_layernorm("mlp.4", state_dict, jax_module.mlp.norm1)
        _load_linear("mlp.6", state_dict, jax_module.mlp.linear2)
        _load_layernorm("mlp.7", state_dict, jax_module.mlp.norm2)
        _load_linear("mlp.9", state_dict, jax_module.mlp.linear3)
        return jax_module

    if isinstance(jax_module, (UNetParameterization, SamplingUNetParameterization)):
        convert_torch_to_jax(torch_module.unet.state_dict(), jax_module.unet)
        return jax_module

    raise TypeError(f"Unsupported parameterization type: {type(jax_module)}")


__all__ = [
    "BaseParameterization",
    "MLPParameterization",
    "SamplingMLPParameterization",
    "SamplingUNetParameterization",
    "UNetParameterization",
    "convert_torch_parameterization_to_jax",
]