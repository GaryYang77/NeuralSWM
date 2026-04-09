# -*- coding: utf-8 -*-
"""MLP network implemented with Flax NNX."""

from __future__ import annotations

import gin
import jax.numpy as jnp
from flax import nnx


@gin.configurable("JaxMLP")
class MLP(nnx.Module):
    """JAX equivalent of networks.mlp_custom.MLP."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        depth: int = 2,
        hidden_dim: int = 256,
        use_layernorm: bool = True,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        if depth < 0:
            raise ValueError("depth must be >= 0")

        rngs = nnx.Rngs(0) if rngs is None else rngs

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depth = depth
        self.hidden_dim = hidden_dim
        self.use_layernorm = use_layernorm

        layers = []
        if depth == 0:
            layers.append(nnx.Linear(in_channels, out_channels, rngs=rngs))
        else:
            layers.append(nnx.Linear(in_channels, hidden_dim, rngs=rngs))
            if use_layernorm:
                layers.append(nnx.LayerNorm(num_features=hidden_dim, epsilon=1e-5, rngs=rngs))

            for _ in range(depth - 1):
                layers.append(nnx.Linear(hidden_dim, hidden_dim, rngs=rngs))
                if use_layernorm:
                    layers.append(nnx.LayerNorm(num_features=hidden_dim, epsilon=1e-5, rngs=rngs))

            layers.append(nnx.Linear(hidden_dim, out_channels, rngs=rngs))

        self.layers = layers

    def __call__(self, x):
        if x.shape[-1] != self.in_channels:
            raise ValueError(f"Expected last dim == {self.in_channels}, got {x.shape[-1]}")

        orig_shape = x.shape[:-1]
        x = jnp.reshape(x, (-1, self.in_channels))

        if self.depth == 0:
            y = self.layers[0](x)
            return jnp.reshape(y, (*orig_shape, self.out_channels))

        for layer in self.layers[:-1]:
            x = layer(x)
            if isinstance(layer, nnx.LayerNorm):
                x = nnx.relu(x)
            elif not self.use_layernorm:
                x = nnx.relu(x)

        y = self.layers[-1](x)
        return jnp.reshape(y, (*orig_shape, self.out_channels))