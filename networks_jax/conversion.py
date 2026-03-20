# -*- coding: utf-8 -*-
"""PyTorch -> Flax NNX weight conversion helpers for G2A."""

from __future__ import annotations

from collections import defaultdict

import jax.numpy as jnp
import numpy as np
from flax import nnx

from .mlp import MLP
from .unet import DoubleConv, Down, OutConv, UNet, Up


def _to_numpy(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _assign(variable, value):
    variable.value = jnp.asarray(value, dtype=variable.value.dtype)


def _join_prefix(prefix, suffix):
    return f"{prefix}.{suffix}" if prefix else suffix


def _load_linear(prefix, torch_state_dict, linear):
    _assign(linear.kernel, _to_numpy(torch_state_dict[f"{prefix}.weight"]).T)
    _assign(linear.bias, _to_numpy(torch_state_dict[f"{prefix}.bias"]))


def _load_layernorm(prefix, torch_state_dict, layernorm):
    _assign(layernorm.scale, _to_numpy(torch_state_dict[f"{prefix}.weight"]))
    _assign(layernorm.bias, _to_numpy(torch_state_dict[f"{prefix}.bias"]))


def _load_conv(prefix, torch_state_dict, conv):
    kernel = _to_numpy(torch_state_dict[f"{prefix}.weight"]).transpose(2, 3, 1, 0)
    _assign(conv.kernel, kernel)
    bias_key = f"{prefix}.bias"
    if hasattr(conv, "bias") and conv.bias is not None and bias_key in torch_state_dict:
        _assign(conv.bias, _to_numpy(torch_state_dict[bias_key]))


def _load_conv_transpose(prefix, torch_state_dict, conv):
    kernel = _to_numpy(torch_state_dict[f"{prefix}.weight"]).transpose(2, 3, 0, 1)
    _assign(conv.kernel, kernel)
    bias_key = f"{prefix}.bias"
    if hasattr(conv, "bias") and conv.bias is not None and bias_key in torch_state_dict:
        _assign(conv.bias, _to_numpy(torch_state_dict[bias_key]))


def _load_batchnorm(prefix, torch_state_dict, batchnorm):
    _assign(batchnorm.scale, _to_numpy(torch_state_dict[f"{prefix}.weight"]))
    _assign(batchnorm.bias, _to_numpy(torch_state_dict[f"{prefix}.bias"]))
    _assign(batchnorm.mean, _to_numpy(torch_state_dict[f"{prefix}.running_mean"]))
    _assign(batchnorm.var, _to_numpy(torch_state_dict[f"{prefix}.running_var"]))


def _load_double_conv(prefix, torch_state_dict, module):
    _load_conv(_join_prefix(prefix, "double_conv.0"), torch_state_dict, module.conv1)
    _load_batchnorm(_join_prefix(prefix, "double_conv.1"), torch_state_dict, module.bn1)
    _load_conv(_join_prefix(prefix, "double_conv.3"), torch_state_dict, module.conv2)
    _load_batchnorm(_join_prefix(prefix, "double_conv.4"), torch_state_dict, module.bn2)


def _load_outconv(prefix, torch_state_dict, module):
    _load_conv(_join_prefix(prefix, "conv"), torch_state_dict, module.conv)


def _load_down(prefix, torch_state_dict, module):
    _load_double_conv(_join_prefix(prefix, "maxpool_conv.1"), torch_state_dict, module.conv)


def _load_up(prefix, torch_state_dict, module):
    if not module.bilinear:
        _load_conv_transpose(_join_prefix(prefix, "up"), torch_state_dict, module.up)
    _load_double_conv(_join_prefix(prefix, "conv"), torch_state_dict, module.conv)


def _load_mlp(torch_state_dict, module):
    prefixes = defaultdict(dict)
    for key in torch_state_dict:
        if not key.startswith("mlp."):
            continue
        prefix = ".".join(key.split(".")[:2])
        prefixes[prefix][key] = torch_state_dict[key]

    ordered_prefixes = sorted(prefixes.keys(), key=lambda name: int(name.split(".")[-1]))
    if len(ordered_prefixes) != len(module.layers):
        raise ValueError(
            f"MLP layer count mismatch: torch={len(ordered_prefixes)} jax={len(module.layers)}"
        )

    for prefix, layer in zip(ordered_prefixes, module.layers):
        if isinstance(layer, nnx.Linear):
            _load_linear(prefix, torch_state_dict, layer)
        elif isinstance(layer, nnx.LayerNorm):
            _load_layernorm(prefix, torch_state_dict, layer)
        else:
            raise TypeError(f"Unsupported MLP layer type: {type(layer)}")


def _load_unet(torch_state_dict, module):
    _load_double_conv("inc", torch_state_dict, module.inc)

    for index, down in enumerate(module.down_layers):
        _load_down(f"down_layers.{index}", torch_state_dict, down)

    for index, up in enumerate(module.up_layers):
        _load_up(f"up_layers.{index}", torch_state_dict, up)

    _load_outconv("outc", torch_state_dict, module.outc)


def convert_torch_to_jax(torch_state_dict, jax_module):
    """Load a PyTorch state_dict into an equivalent Flax NNX module."""
    if isinstance(jax_module, MLP):
        _load_mlp(torch_state_dict, jax_module)
        return jax_module

    if isinstance(jax_module, UNet):
        _load_unet(torch_state_dict, jax_module)
        return jax_module

    if isinstance(jax_module, DoubleConv):
        _load_double_conv("", torch_state_dict, jax_module)
        return jax_module

    if isinstance(jax_module, Down):
        _load_down("", torch_state_dict, jax_module)
        return jax_module

    if isinstance(jax_module, Up):
        _load_up("", torch_state_dict, jax_module)
        return jax_module

    if isinstance(jax_module, OutConv):
        _load_outconv("", torch_state_dict, jax_module)
        return jax_module

    raise TypeError(f"Unsupported module type for conversion: {type(jax_module)}")