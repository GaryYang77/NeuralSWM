# -*- coding: utf-8 -*-
"""No-op spectra and spatial mappers for NeuralWave JAX."""

from __future__ import annotations

import gin
import jax.numpy as jnp


@gin.register("JaxBaseSpecMapper")
class BaseSpecMapper:
    def __call__(self, spectra_valid, environdata=None):
        del environdata
        return jnp.asarray(spectra_valid)


@gin.register("JaxBaseSpatialMapper")
class BaseSpatialMapper:
    def __call__(self, spectra, environdata=None, mask=None):
        del environdata, mask
        return jnp.asarray(spectra)


__all__ = [
    "BaseSpatialMapper",
    "BaseSpecMapper",
]