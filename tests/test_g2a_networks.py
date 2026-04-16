# -*- coding: utf-8 -*-
"""G2A network consistency tests: JAX Flax NNX vs PyTorch."""

import os
import sys
import time

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from networks import MLP as TorchMLP
from networks import UNet as TorchUNet
from networks_jax import MLP as JaxMLP
from networks_jax import UNet as JaxUNet
from networks_jax import convert_torch_to_jax


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _block_until_ready(value):
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    return value


def _benchmark_networks(torch_forward, jax_eager_forward, jax_jit_forward, *, num_warmup=2, num_runs=5):
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = torch_forward()

    for _ in range(num_warmup):
        _block_until_ready(jax_eager_forward())

    compile_start = time.perf_counter()
    _block_until_ready(jax_jit_forward())
    jax_jit_first_run = time.perf_counter() - compile_start

    torch_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            torch_out = torch_forward()
            if isinstance(torch_out, torch.Tensor):
                torch_out.detach().cpu()
            torch_times.append(time.perf_counter() - start)

    jax_eager_times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        eager_out = jax_eager_forward()
        _block_until_ready(eager_out)
        jax_eager_times.append(time.perf_counter() - start)

    jax_jit_times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        jitted_out = jax_jit_forward()
        _block_until_ready(jitted_out)
        jax_jit_times.append(time.perf_counter() - start)

    return {
        "torch_mean": float(np.mean(torch_times)),
        "torch_std": float(np.std(torch_times)),
        "jax_eager_mean": float(np.mean(jax_eager_times)),
        "jax_eager_std": float(np.std(jax_eager_times)),
        "jax_jit_first_run": float(jax_jit_first_run),
        "jax_jit_mean": float(np.mean(jax_jit_times)),
        "jax_jit_std": float(np.std(jax_jit_times)),
    }


class TestMLPConsistency:
    @pytest.mark.consistency
    @pytest.mark.parametrize(
        ("in_channels", "out_channels", "depth", "hidden_dim", "use_layernorm"),
        [
            (128, 720, 3, 256, True),
            (32, 5, 1, 64, False),
            (16, 7, 0, 32, True),
        ],
    )
    def test_mlp_forward_consistency(self, in_channels, out_channels, depth, hidden_dim, use_layernorm):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)

        torch_mlp = TorchMLP(
            in_channels=in_channels,
            out_channels=out_channels,
            depth=depth,
            hidden_dim=hidden_dim,
            use_layernorm=use_layernorm,
        )
        jax_mlp = JaxMLP(
            in_channels=in_channels,
            out_channels=out_channels,
            depth=depth,
            hidden_dim=hidden_dim,
            use_layernorm=use_layernorm,
            rngs=nnx.Rngs(0),
        )
        convert_torch_to_jax(torch_mlp.state_dict(), jax_mlp)

        x_np = rng.standard_normal((8, 3, in_channels), dtype=np.float32)
        torch_out = torch_mlp(torch.tensor(x_np)).detach().cpu().numpy()
        jax_out = np.asarray(jax_mlp(jnp.asarray(x_np)))

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-2, rtol=5e-2)

    @pytest.mark.consistency
    def test_mlp_weight_conversion_transposes_linear_kernels(self):
        torch.manual_seed(1)

        torch_mlp = TorchMLP(
            in_channels=10,
            out_channels=6,
            depth=2,
            hidden_dim=12,
            use_layernorm=True,
        )
        jax_mlp = JaxMLP(
            in_channels=10,
            out_channels=6,
            depth=2,
            hidden_dim=12,
            use_layernorm=True,
            rngs=nnx.Rngs(1),
        )
        convert_torch_to_jax(torch_mlp.state_dict(), jax_mlp)

        first_torch_linear = torch_mlp.mlp[0].weight.detach().cpu().numpy()
        first_jax_linear = np.asarray(jax_mlp.layers[0].kernel.value)
        np.testing.assert_allclose(first_jax_linear, first_torch_linear.T, atol=0.0, rtol=0.0)

    @pytest.mark.jit
    def test_mlp_jit_compilable(self):
        model = JaxMLP(
            in_channels=16,
            out_channels=4,
            depth=2,
            hidden_dim=32,
            use_layernorm=True,
            rngs=nnx.Rngs(2),
        )
        x = jnp.ones((5, 16), dtype=jnp.float32)
        jitted = nnx.jit(model)
        y = jitted(x)
        assert y.shape == (5, 4)

    @pytest.mark.slow
    def test_mlp_timing_comparison(self):
        torch.manual_seed(5)
        rng = np.random.default_rng(5)

        torch_mlp = TorchMLP(
            in_channels=128,
            out_channels=720,
            depth=3,
            hidden_dim=256,
            use_layernorm=True,
        )
        torch_mlp.eval()

        jax_mlp = JaxMLP(
            in_channels=128,
            out_channels=720,
            depth=3,
            hidden_dim=256,
            use_layernorm=True,
            rngs=nnx.Rngs(5),
        )
        convert_torch_to_jax(torch_mlp.state_dict(), jax_mlp)

        x_np = rng.standard_normal((64, 3, 128), dtype=np.float32)
        torch_x = torch.tensor(x_np)
        jax_x = jnp.asarray(x_np)
        jitted = nnx.jit(jax_mlp)

        timings = _benchmark_networks(
            torch_forward=lambda: torch_mlp(torch_x),
            jax_eager_forward=lambda: jax_mlp(jax_x),
            jax_jit_forward=lambda: jitted(jax_x),
        )

        print("\nMLP timing comparison (seconds)")
        print(f"Torch mean/std: {timings['torch_mean']:.6f} / {timings['torch_std']:.6f}")
        print(f"JAX eager mean/std: {timings['jax_eager_mean']:.6f} / {timings['jax_eager_std']:.6f}")
        print(f"JAX jit first run: {timings['jax_jit_first_run']:.6f}")
        print(f"JAX jit mean/std: {timings['jax_jit_mean']:.6f} / {timings['jax_jit_std']:.6f}")
        print(f"JAX eager / Torch: {timings['jax_eager_mean'] / timings['torch_mean']:.3f}")
        print(f"JAX jit / Torch: {timings['jax_jit_mean'] / timings['torch_mean']:.3f}")

        assert timings["torch_mean"] > 0.0
        assert timings["jax_eager_mean"] > 0.0
        assert timings["jax_jit_first_run"] > 0.0
        assert timings["jax_jit_mean"] > 0.0


class TestUNetConsistency:
    @pytest.mark.consistency
    def test_unet_forward_consistency(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)

        torch_unet = TorchUNet(
            in_channels=4,
            out_channels=2,
            base_channels=8,
            depth=2,
            bilinear=True,
        )
        torch_unet.eval()

        jax_unet = JaxUNet(
            in_channels=4,
            out_channels=2,
            base_channels=8,
            depth=2,
            bilinear=True,
            rngs=nnx.Rngs(0),
        )
        convert_torch_to_jax(torch_unet.state_dict(), jax_unet)

        x_np = rng.standard_normal((2, 4, 24, 30), dtype=np.float32)
        with torch.no_grad():
            torch_out = torch_unet(torch.tensor(x_np)).detach().cpu().numpy()
        jax_out = np.asarray(jax_unet(jnp.asarray(x_np), use_running_average=True))

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-2, rtol=5e-2)

    @pytest.mark.consistency
    def test_unet_weight_conversion_transposes_conv_kernels(self):
        torch.manual_seed(3)

        torch_unet = TorchUNet(
            in_channels=3,
            out_channels=1,
            base_channels=4,
            depth=2,
            bilinear=False,
        )
        jax_unet = JaxUNet(
            in_channels=3,
            out_channels=1,
            base_channels=4,
            depth=2,
            bilinear=False,
            rngs=nnx.Rngs(3),
        )
        convert_torch_to_jax(torch_unet.state_dict(), jax_unet)

        first_torch_conv = torch_unet.inc.double_conv[0].weight.detach().cpu().numpy()
        first_jax_conv = np.asarray(jax_unet.inc.conv1.kernel.value)
        np.testing.assert_allclose(first_jax_conv, first_torch_conv.transpose(2, 3, 1, 0), atol=0.0, rtol=0.0)

    @pytest.mark.jit
    def test_unet_jit_compilable(self):
        model = JaxUNet(
            in_channels=2,
            out_channels=1,
            base_channels=4,
            depth=2,
            bilinear=True,
            rngs=nnx.Rngs(4),
        )
        x = jnp.ones((1, 2, 24, 30), dtype=jnp.float32)
        jitted = nnx.jit(lambda inputs: model(inputs, use_running_average=True))
        y = jitted(x)
        assert y.shape == (1, 1, 24, 30)

    @pytest.mark.slow
    def test_unet_timing_comparison(self):
        torch.manual_seed(6)
        rng = np.random.default_rng(6)

        torch_unet = TorchUNet(
            in_channels=4,
            out_channels=2,
            base_channels=8,
            depth=2,
            bilinear=True,
        )
        torch_unet.eval()

        jax_unet = JaxUNet(
            in_channels=4,
            out_channels=2,
            base_channels=8,
            depth=2,
            bilinear=True,
            rngs=nnx.Rngs(6),
        )
        convert_torch_to_jax(torch_unet.state_dict(), jax_unet)

        x_np = rng.standard_normal((8, 4, 24, 30), dtype=np.float32)
        torch_x = torch.tensor(x_np)
        jax_x = jnp.asarray(x_np)
        jitted = nnx.jit(lambda inputs: jax_unet(inputs, use_running_average=True))

        timings = _benchmark_networks(
            torch_forward=lambda: torch_unet(torch_x),
            jax_eager_forward=lambda: jax_unet(jax_x, use_running_average=True),
            jax_jit_forward=lambda: jitted(jax_x),
        )

        print("\nUNet timing comparison (seconds)")
        print(f"Torch mean/std: {timings['torch_mean']:.6f} / {timings['torch_std']:.6f}")
        print(f"JAX eager mean/std: {timings['jax_eager_mean']:.6f} / {timings['jax_eager_std']:.6f}")
        print(f"JAX jit first run: {timings['jax_jit_first_run']:.6f}")
        print(f"JAX jit mean/std: {timings['jax_jit_mean']:.6f} / {timings['jax_jit_std']:.6f}")
        print(f"JAX eager / Torch: {timings['jax_eager_mean'] / timings['torch_mean']:.3f}")
        print(f"JAX jit / Torch: {timings['jax_jit_mean'] / timings['torch_mean']:.3f}")

        assert timings["torch_mean"] > 0.0
        assert timings["jax_eager_mean"] > 0.0
        assert timings["jax_jit_first_run"] > 0.0
        assert timings["jax_jit_mean"] > 0.0