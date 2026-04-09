# -*- coding: utf-8 -*-
"""UNet components implemented with Flax NNX."""

from __future__ import annotations

import gin
import jax.numpy as jnp
from flax import nnx


def _nchw_to_nhwc(x):
    return jnp.transpose(x, (0, 2, 3, 1))


def _nhwc_to_nchw(x):
    return jnp.transpose(x, (0, 3, 1, 2))


def _resize_bilinear_align_corners(x, scale_factor=2):
    batch_size, in_height, in_width, channels = x.shape
    out_height = in_height * scale_factor
    out_width = in_width * scale_factor

    ys = jnp.linspace(0.0, max(in_height - 1, 0), out_height, dtype=x.dtype)
    xs = jnp.linspace(0.0, max(in_width - 1, 0), out_width, dtype=x.dtype)

    y0 = jnp.floor(ys).astype(jnp.int32)
    x0 = jnp.floor(xs).astype(jnp.int32)
    y1 = jnp.clip(y0 + 1, 0, max(in_height - 1, 0))
    x1 = jnp.clip(x0 + 1, 0, max(in_width - 1, 0))

    wy = (ys - y0.astype(x.dtype)).reshape(1, out_height, 1, 1)
    wx = (xs - x0.astype(x.dtype)).reshape(1, 1, out_width, 1)

    top_left = x[:, y0[:, None], x0[None, :], :]
    top_right = x[:, y0[:, None], x1[None, :], :]
    bottom_left = x[:, y1[:, None], x0[None, :], :]
    bottom_right = x[:, y1[:, None], x1[None, :], :]

    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bottom_left * (1.0 - wx) + bottom_right * wx
    return top * (1.0 - wy) + bottom * wy


def _pad_or_crop_to_match(x, target_height, target_width):
    current_height = x.shape[1]
    current_width = x.shape[2]

    diff_height = target_height - current_height
    diff_width = target_width - current_width

    if diff_height < 0:
        crop_top = (-diff_height) // 2
        crop_bottom = (-diff_height) - crop_top
        x = x[:, crop_top: current_height - crop_bottom, :, :]

    if diff_width < 0:
        crop_left = (-diff_width) // 2
        crop_right = (-diff_width) - crop_left
        x = x[:, :, crop_left: current_width - crop_right, :]

    if diff_height > 0 or diff_width > 0:
        pad_top = max(diff_height, 0) // 2
        pad_bottom = max(diff_height, 0) - pad_top
        pad_left = max(diff_width, 0) // 2
        pad_right = max(diff_width, 0) - pad_left
        x = jnp.pad(
            x,
            ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )

    return x


@gin.configurable
class DoubleConv(nnx.Module):
    """Double convolution block: Conv -> BatchNorm -> ReLU -> Conv -> BatchNorm -> ReLU."""

    def __init__(self, in_channels, out_channels, *, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(3, 3),
            padding="SAME",  # SAME means the output has the same spatial dimensions as the input when the stride is 1
            use_bias=False,
            rngs=rngs,
        )
        self.bn1 = nnx.BatchNorm(num_features=out_channels, rngs=rngs)
        self.conv2 = nnx.Conv(
            in_features=out_channels,
            out_features=out_channels,
            kernel_size=(3, 3),
            padding="SAME",
            use_bias=False,
            rngs=rngs,
        )
        self.bn2 = nnx.BatchNorm(num_features=out_channels, rngs=rngs)

    # use_running_average is used to determine whether to: 
    # 1. use the running average (usually computed during training) of batch statistics (for inference) 
    # 2. use the batch statistics (for training), which are computed from the current batch of data
    def __call__(self, x, *, use_running_average: bool = False):
        x = self.conv1(x)
        x = self.bn1(x, use_running_average=use_running_average)
        x = nnx.relu(x)
        x = self.conv2(x)
        x = self.bn2(x, use_running_average=use_running_average)
        x = nnx.relu(x)
        return x


@gin.configurable
class Down(nnx.Module):
    """Downsampling block: AvgPool2d + DoubleConv."""

    def __init__(self, in_channels, out_channels, *, rngs: nnx.Rngs):
        self.conv = DoubleConv(in_channels, out_channels, rngs=rngs)

    def __call__(self, x, *, use_running_average: bool = False):
        x = nnx.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding="VALID")
        return self.conv(x, use_running_average=use_running_average)


@gin.configurable
class Up(nnx.Module):
    """Upsampling block with bilinear resize or transposed convolution."""

    def __init__(self, in_channels, out_channels, bilinear=True, *, rngs: nnx.Rngs):
        self.bilinear = bilinear
        if bilinear:
            self.up = None
            self.conv = DoubleConv(in_channels, out_channels, rngs=rngs)
        else:
            self.up = nnx.ConvTranspose(
                in_features=in_channels,
                out_features=in_channels // 2,
                kernel_size=(2, 2),
                strides=(2, 2),
                padding="VALID",  # VALID means no padding, the output size will be smaller than the input if the kernel size is greater than 1
                rngs=rngs,
            )
            self.conv = DoubleConv(in_channels, out_channels, rngs=rngs)

    def __call__(self, x1, x2, *, use_running_average: bool = False):
        if self.bilinear:
            x1 = _resize_bilinear_align_corners(x1, scale_factor=2)
        else:
            x1 = self.up(x1)

        x1 = _pad_or_crop_to_match(x1, x2.shape[1], x2.shape[2])
        x = jnp.concatenate([x2, x1], axis=-1)
        return self.conv(x, use_running_average=use_running_average)


@gin.configurable
class OutConv(nnx.Module):
    """Final 1x1 projection layer."""

    def __init__(self, in_channels, out_channels, *, rngs: nnx.Rngs):
        self.conv = nnx.Conv(
            in_features=in_channels,
            out_features=out_channels,
            kernel_size=(1, 1),
            padding="VALID",
            rngs=rngs,
        )

    def __call__(self, x):
        return self.conv(x)


@gin.configurable("JaxUNet")
class UNet(nnx.Module):
    """JAX equivalent of networks.unet_custom.UNet."""

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        base_channels=64,
        depth=4,
        bilinear=True,
        *,
        rngs: nnx.Rngs | None = None,
    ):
        if depth < 1:
            raise ValueError("depth must be at least 1")

        rngs = nnx.Rngs(0) if rngs is None else rngs

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        self.bilinear = bilinear

        channels = [base_channels]
        for index in range(depth):
            channels.append(base_channels * (2 ** (index + 1)))
        self.channels = channels

        self.inc = DoubleConv(in_channels, channels[0], rngs=rngs)
        self.down_layers = [
            Down(channels[index], channels[index + 1], rngs=rngs)
            for index in range(depth)
        ]
        self.up_layers = [
            Up(channels[depth - index] + channels[depth - index - 1], channels[depth - index - 1], bilinear, rngs=rngs)
            for index in range(depth)
        ]
        self.outc = OutConv(channels[0], out_channels, rngs=rngs)

    def __call__(self, x, *, use_running_average: bool = False):
        x = _nchw_to_nhwc(x)
        skip_connections = []

        x = self.inc(x, use_running_average=use_running_average)
        skip_connections.append(x)

        for down in self.down_layers:
            x = down(x, use_running_average=use_running_average)
            skip_connections.append(x)

        skip_connections.pop()

        for up in self.up_layers:
            skip_x = skip_connections.pop()
            x = up(x, skip_x, use_running_average=use_running_average)

        logits = self.outc(x)
        return _nhwc_to_nchw(logits)