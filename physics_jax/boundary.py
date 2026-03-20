# -*- coding: utf-8 -*-
"""Pure JAX boundary utilities for NeuralWave."""

import gin
import jax
import jax.numpy as jnp


def _zeros_like_boundary(array: jax.Array) -> jax.Array:
    return jnp.zeros((), dtype=array.dtype)


@gin.register
def update_period_boundary(array: jax.Array) -> jax.Array:
    """Apply periodic boundary updates on the horizontal and vertical grid edges."""
    updated = array
    updated = updated.at[:, 0:1, ...].set(updated[:, -2:-1, ...])
    updated = updated.at[:, -1:, ...].set(updated[:, 1:2, ...])
    updated = updated.at[:, :, 0:1, ...].set(updated[:, :, -2:-1, ...])
    updated = updated.at[:, :, -1:, ...].set(updated[:, :, 1:2, ...])
    return updated


@gin.register
def update_close_boundary(array: jax.Array) -> jax.Array:
    """Apply replicate boundary updates on all spatial edges."""
    updated = array
    updated = updated.at[:, 0:1, ...].set(updated[:, 1:2, ...])
    updated = updated.at[:, -1:, ...].set(updated[:, -2:-1, ...])
    updated = updated.at[:, :, 0:1, ...].set(updated[:, :, 1:2, ...])
    updated = updated.at[:, :, -1:, ...].set(updated[:, :, -2:-1, ...])
    return updated


@gin.register
def update_absorb_boundary(array: jax.Array) -> jax.Array:
    """Keep the interior region and zero out all spatial boundaries."""
    interior = jnp.zeros_like(array, dtype=bool)
    interior = interior.at[:, 1:-1, 1:-1, ...].set(True)
    return jnp.where(interior, array, _zeros_like_boundary(array))


@gin.register
def update_absorb_boundary_global(array: jax.Array) -> jax.Array:
    """Keep the interior latitude band and zero out the top and bottom edges."""
    interior = jnp.zeros_like(array, dtype=bool)
    interior = interior.at[:, :, 1:-1, ...].set(True)
    return jnp.where(interior, array, _zeros_like_boundary(array))


@gin.register
def update_simple_boundary(array: jax.Array) -> jax.Array:
    """Apply absorb boundaries in x and periodic boundaries in y."""
    updated = update_absorb_boundary(array)
    updated = updated.at[:, :, 0:1, ...].set(array[:, :, -2:-1, ...])
    updated = updated.at[:, :, -1:, ...].set(array[:, :, 1:2, ...])
    return updated


@gin.register
def apply_boundary_condition(
    spectra: jax.Array,
    boundary_condition: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    """Apply external boundary spectra and mask out land points."""
    mask_expanded = jnp.expand_dims(jnp.expand_dims(mask.astype(bool), axis=-1), axis=-1)
    mask_expanded = jnp.broadcast_to(mask_expanded, spectra.shape)
    boundary_mask = jnp.sum(boundary_condition, axis=(-1, -2)) > 0
    boundary_mask_expanded = jnp.expand_dims(jnp.expand_dims(boundary_mask, axis=-1), axis=-1)
    boundary_mask_expanded = jnp.broadcast_to(boundary_mask_expanded, spectra.shape)
    spectra_masked = jnp.where(mask_expanded, spectra, _zeros_like_boundary(spectra))
    return jnp.where(boundary_mask_expanded, boundary_condition, spectra_masked)


__all__ = [
    "apply_boundary_condition",
    "update_absorb_boundary",
    "update_absorb_boundary_global",
    "update_close_boundary",
    "update_period_boundary",
    "update_simple_boundary",
]