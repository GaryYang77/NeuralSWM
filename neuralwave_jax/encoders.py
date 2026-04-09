# -*- coding: utf-8 -*-
"""Encoder modules for NeuralWave JAX."""

from __future__ import annotations

from typing import Any

import gin
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from neuralwave_jax.mappers import BaseSpatialMapper, BaseSpecMapper
from neuralwave_jax.transforms import BaseDeTransform, BaseEnTransform


def _as_array(value: Any):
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
    if hasattr(value, "__dlpack__") and hasattr(value, "__dlpack_device__"):
        try:
            return jax.dlpack.from_dlpack(value)
        except (TypeError, ValueError, RuntimeError, BufferError):
            pass
    if hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    return jnp.asarray(value)


@gin.register("JaxBaseEncoder")
class BaseEncoder(nnx.Module):
    def __init__(
        self,
        spectra_entransform: BaseEnTransform = gin.REQUIRED,
        spectra_detransform: BaseDeTransform = gin.REQUIRED,
        spectra_mapper: BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: BaseSpatialMapper = gin.REQUIRED,
    ):
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper

    def __call__(self, spectra, environdata=None, mask=None):
        spectra = _as_array(spectra)
        mask = _as_array(mask)
        spectra_valid = self.spectra_entransform(spectra, mask=mask)
        spectra_valid = self.spectra_mapper(spectra_valid, environdata=environdata)
        spectra = self.spectra_detransform(spectra_valid, mask=mask)
        return self.spatial_mapper(spectra, environdata=environdata, mask=mask)


def convert_torch_encoder_to_jax(torch_module, jax_module: BaseEncoder) -> BaseEncoder:
    del torch_module
    return jax_module


__all__ = [
    "BaseEncoder",
    "convert_torch_encoder_to_jax",
]