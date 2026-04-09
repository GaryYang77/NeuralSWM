# -*- coding: utf-8 -*-
"""Decoder modules for NeuralWave JAX."""

from __future__ import annotations

import gin
from flax import nnx

from neuralwave_jax.encoders import _as_array
from neuralwave_jax.mappers import BaseSpatialMapper, BaseSpecMapper
from neuralwave_jax.transforms import BaseDeTransform, BaseEnTransform


@gin.register("JaxBaseDecoder")
class BaseDecoder(nnx.Module):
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


def convert_torch_decoder_to_jax(torch_module, jax_module: BaseDecoder) -> BaseDecoder:
    del torch_module
    return jax_module


__all__ = [
    "BaseDecoder",
    "convert_torch_decoder_to_jax",
]