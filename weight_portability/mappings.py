"""Pure data mapping rules for known portable parameter sets."""

from __future__ import annotations

from typing import Any


def _conv_rule(torch: str, jax: str, torch_shape: tuple[int, ...], jax_shape: tuple[int, ...]) -> dict[str, Any]:
    return {
        "torch": torch,
        "jax": jax,
        "layout": "conv2d",
        "torch_shape": torch_shape,
        "jax_shape": jax_shape,
    }


def _identity_rule(torch: str, jax: str, shape: tuple[int, ...]) -> dict[str, Any]:
    return {
        "torch": torch,
        "jax": jax,
        "layout": "identity",
        "torch_shape": shape,
        "jax_shape": shape,
    }


def _double_conv_rules(torch_prefix: str, jax_prefix: str, in_channels: int, out_channels: int) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = [
        _conv_rule(
            f"{torch_prefix}.double_conv.0.weight",
            f"{jax_prefix}.conv1.kernel",
            (out_channels, in_channels, 3, 3),
            (3, 3, in_channels, out_channels),
        ),
        _identity_rule(f"{torch_prefix}.double_conv.1.weight", f"{jax_prefix}.bn1.scale", (out_channels,)),
        _identity_rule(f"{torch_prefix}.double_conv.1.bias", f"{jax_prefix}.bn1.bias", (out_channels,)),
        _identity_rule(f"{torch_prefix}.double_conv.1.running_mean", f"{jax_prefix}.bn1.mean", (out_channels,)),
        _identity_rule(f"{torch_prefix}.double_conv.1.running_var", f"{jax_prefix}.bn1.var", (out_channels,)),
        _conv_rule(
            f"{torch_prefix}.double_conv.3.weight",
            f"{jax_prefix}.conv2.kernel",
            (out_channels, out_channels, 3, 3),
            (3, 3, out_channels, out_channels),
        ),
        _identity_rule(f"{torch_prefix}.double_conv.4.weight", f"{jax_prefix}.bn2.scale", (out_channels,)),
        _identity_rule(f"{torch_prefix}.double_conv.4.bias", f"{jax_prefix}.bn2.bias", (out_channels,)),
        _identity_rule(f"{torch_prefix}.double_conv.4.running_mean", f"{jax_prefix}.bn2.mean", (out_channels,)),
        _identity_rule(f"{torch_prefix}.double_conv.4.running_var", f"{jax_prefix}.bn2.var", (out_channels,)),
    ]
    return rules


def _batchnorm_tracking_keys(torch_prefix: str) -> list[str]:
    return [
        f"{torch_prefix}.double_conv.1.num_batches_tracked",
        f"{torch_prefix}.double_conv.4.num_batches_tracked",
    ]


def _build_unet_parameterization_mapping(
    *,
    in_channels: int,
    out_channels: int,
    base_channels: int,
    depth: int,
) -> dict[str, Any]:
    channels = [base_channels]
    for index in range(depth):
        channels.append(base_channels * (2 ** (index + 1)))

    rules: list[dict[str, Any]] = []
    torch_only_buffers: dict[str, int] = {}

    def add_double_conv(torch_prefix: str, jax_prefix: str, in_ch: int, out_ch: int) -> None:
        rules.extend(_double_conv_rules(torch_prefix, jax_prefix, in_ch, out_ch))
        for key in _batchnorm_tracking_keys(torch_prefix):
            torch_only_buffers[key] = 0

    add_double_conv("unet.inc", "unet.inc", in_channels, channels[0])

    for index in range(depth):
        add_double_conv(
            f"unet.down_layers.{index}.maxpool_conv.1",
            f"unet.down_layers.{index}.conv",
            channels[index],
            channels[index + 1],
        )

    for index in range(depth):
        up_in_channels = channels[depth - index] + channels[depth - index - 1]
        up_out_channels = channels[depth - index - 1]
        add_double_conv(
            f"unet.up_layers.{index}.conv",
            f"unet.up_layers.{index}.conv",
            up_in_channels,
            up_out_channels,
        )

    rules.append(
        _conv_rule(
            "unet.outc.conv.weight",
            "unet.outc.conv.kernel",
            (out_channels, channels[0], 1, 1),
            (1, 1, channels[0], out_channels),
        )
    )
    rules.append(_identity_rule("unet.outc.conv.bias", "unet.outc.conv.bias", (out_channels,)))

    return {
        "name": "model_unetParam_c5/UNetParameterization",
        "rules": rules,
        "ignore_torch_keys": sorted(torch_only_buffers),
        "torch_only_buffers": torch_only_buffers,
        "ignore_jax_keys": [],
        "metadata": {
            "in_channels": in_channels,
            "out_channels": out_channels,
            "base_channels": base_channels,
            "depth": depth,
            "bilinear": True,
        },
    }


UNET_PARAMETERIZATION_C5_MAPPING = _build_unet_parameterization_mapping(
    in_channels=4,
    out_channels=1,
    base_channels=32,
    depth=4,
)


__all__ = ["UNET_PARAMETERIZATION_C5_MAPPING"]
