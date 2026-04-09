# -*- coding: utf-8 -*-
"""Shape-preserving spectra transforms for NeuralWave JAX."""

from __future__ import annotations

import gin
import jax.numpy as jnp


def _normalize_mask(mask):
    if mask is None:
        return None
    mask = jnp.asarray(mask)
    if mask.ndim == 5:
        return jnp.squeeze(jnp.squeeze(mask, axis=-1), axis=-1)
    if mask.ndim == 4:
        return jnp.squeeze(mask, axis=-1)
    if mask.ndim != 3:
        raise ValueError(f"Expected mask with 3/4/5 dims, got shape {mask.shape}")
    return mask


@gin.register("JaxNoEnTransform")
class NoEnTransform:
    def __call__(self, spectra, mask=None):
        spectra = jnp.asarray(spectra)
        batch_size, height, width, depth, freq = spectra.shape
        return jnp.reshape(spectra, (batch_size, height * width, depth, freq))


@gin.register("JaxNoDeTransform")
class NoDeTransform:
    def __call__(self, spectra_valid, mask=None):
        if mask is None:
            raise ValueError("mask is required for NoDeTransform")
        mask = _normalize_mask(mask)
        batch_size, height, width = mask.shape
        depth, freq = spectra_valid.shape[-2:]
        return jnp.reshape(jnp.asarray(spectra_valid), (batch_size, height, width, depth, freq))


@gin.register("JaxBaseEnTransform")
class BaseEnTransform:
    def __call__(self, spectra, mask=None):
        spectra = jnp.asarray(spectra)
        mask = _normalize_mask(mask)
        if mask is None:
            return spectra
        return spectra * mask[..., None, None]


@gin.register("JaxBaseDeTransform")
class BaseDeTransform:
    def __call__(self, spectra, mask=None):
        spectra = jnp.asarray(spectra)
        mask = _normalize_mask(mask)
        if mask is None:
            return spectra
        return spectra * mask[..., None, None]


__all__ = [
    "BaseDeTransform",
    "BaseEnTransform",
    "NoDeTransform",
    "NoEnTransform",
]