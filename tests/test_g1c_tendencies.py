# -*- coding: utf-8 -*-
"""G1C tendency consistency tests: JAX vs PyTorch."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from physics_jax.physics import compute_group_velocity, solve_wavenumber
from physics_jax.tendencies import (
    k_tendency,
    neural_k_tendency,
    neural_theta_tendency,
    sampling_neural_k_tendency,
    sampling_neural_theta_tendency,
    theta_tendency,
    x_tendency,
    y_tendency,
)
from waden_hpc.flux_calculation import QuickestFlux as TorchQuickestFlux
from waden_hpc.flux_calculation import WavenumberFlux as TorchWavenumberFlux
from waden_hpc.physics_calculation import calculate_depth_dispersion_derivative as torch_dsdd
from waden_hpc.tendencies import (
    KTendency as TorchKTendency,
    NeuralKTendency as TorchNeuralKTendency,
    NeuralThetaTendency as TorchNeuralThetaTendency,
    SamplingNeuralKTendency as TorchSamplingNeuralKTendency,
    SamplingNeuralThetaTendency as TorchSamplingNeuralThetaTendency,
    ThetaTendency as TorchThetaTendency,
    XTendency as TorchXTendency,
    YTendency as TorchYTendency,
)


def _to_torch(array):
    if isinstance(array, str):
        return array
    if np.isscalar(array):
        return array
    return torch.tensor(np.asarray(array), dtype=torch.float32)


def _layer_norm(x, weight, bias, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    normalized = (x - mean) / jnp.sqrt(var + eps)
    return normalized * weight + bias


def _jax_network_from_torch(torch_network):
    linear1 = torch_network[0]
    layer_norm1 = torch_network[1]
    linear2 = torch_network[3]
    layer_norm2 = torch_network[4]
    linear3 = torch_network[6]

    params = {
        "linear1_weight": jnp.array(linear1.weight.detach().cpu().numpy()),
        "linear1_bias": jnp.array(linear1.bias.detach().cpu().numpy()),
        "layer_norm1_weight": jnp.array(layer_norm1.weight.detach().cpu().numpy()),
        "layer_norm1_bias": jnp.array(layer_norm1.bias.detach().cpu().numpy()),
        "layer_norm1_eps": layer_norm1.eps,
        "linear2_weight": jnp.array(linear2.weight.detach().cpu().numpy()),
        "linear2_bias": jnp.array(linear2.bias.detach().cpu().numpy()),
        "layer_norm2_weight": jnp.array(layer_norm2.weight.detach().cpu().numpy()),
        "layer_norm2_bias": jnp.array(layer_norm2.bias.detach().cpu().numpy()),
        "layer_norm2_eps": layer_norm2.eps,
        "linear3_weight": jnp.array(linear3.weight.detach().cpu().numpy()),
        "linear3_bias": jnp.array(linear3.bias.detach().cpu().numpy()),
    }

    def forward(inputs):
        x = inputs @ params["linear1_weight"].T + params["linear1_bias"]
        x = _layer_norm(x, params["layer_norm1_weight"], params["layer_norm1_bias"], params["layer_norm1_eps"])
        x = jax.nn.relu(x)
        x = x @ params["linear2_weight"].T + params["linear2_bias"]
        x = _layer_norm(x, params["layer_norm2_weight"], params["layer_norm2_bias"], params["layer_norm2_eps"])
        x = jax.nn.relu(x)
        return x @ params["linear3_weight"].T + params["linear3_bias"]

    return forward


@pytest.fixture(scope="module")
def tendency_inputs():
    rng = np.random.default_rng(123)
    torch.manual_seed(0)

    batch_size, nlon, nlat, ndir, nfreq = 2, 6, 5, 6, 5

    spectra = rng.uniform(0.0, 2.0, size=(batch_size, nlon, nlat, ndir, nfreq)).astype(np.float32)
    depth = rng.uniform(15.0, 250.0, size=(batch_size, nlon, nlat, 1, 1)).astype(np.float32)
    depth[:, 0, 0, 0, 0] = 0.0
    depth[:, -1, -1, 0, 0] = 0.0
    land_mask = (depth > 0).astype(np.float32)

    freq = np.linspace(0.05, 0.25, nfreq, dtype=np.float32).reshape(1, 1, 1, 1, nfreq)
    theta = np.linspace(-np.pi, np.pi, ndir, endpoint=False, dtype=np.float32).reshape(1, 1, 1, ndir, 1)
    lat = np.linspace(-0.55, 0.55, nlat, dtype=np.float32).reshape(1, 1, nlat, 1, 1)
    lat = np.broadcast_to(lat, (batch_size, nlon, nlat, 1, 1)).copy()
    cosLAT = np.cos(lat).astype(np.float32)

    DdDx = rng.uniform(-1.5e-2, 1.5e-2, size=(batch_size, nlon, nlat, 1, 1)).astype(np.float32)
    DdDy = rng.uniform(-1.5e-2, 1.5e-2, size=(batch_size, nlon, nlat, 1, 1)).astype(np.float32)

    wavenum = np.asarray(solve_wavenumber(jnp.array(freq), jnp.array(depth)))
    Cg = np.asarray(compute_group_velocity(jnp.array(freq), jnp.array(wavenum), jnp.array(depth)))
    wavenum = np.where(land_mask, wavenum, 0.0)
    Cg = np.where(land_mask, Cg, 0.0)
    wavenum = np.broadcast_to(wavenum, spectra.shape).copy()
    Cg = np.broadcast_to(Cg, spectra.shape).copy()

    metadata = {
        "coordinate_type": "Spherical",
        "FACHFA": np.broadcast_to(rng.uniform(0.8, 1.2, size=(batch_size, nlon, nlat, 1, 1)).astype(np.float32), spectra.shape).copy(),
        "Dlon": np.full((1, nlon, nlat, 1, 1), 0.01, dtype=np.float32),
        "Dlat": np.full((1, nlon, nlat, 1, 1), 0.01, dtype=np.float32),
        "r_earth": 6_371_000.0,
        "cosLAT": np.broadcast_to(cosLAT, spectra.shape).copy(),
        "sinTheta": np.broadcast_to(np.sin(theta).astype(np.float32), spectra.shape).copy(),
        "cosTheta": np.broadcast_to(np.cos(theta).astype(np.float32), spectra.shape).copy(),
        "FACVX": np.broadcast_to(rng.uniform(0.9, 1.1, size=(1, nlon, nlat, 1, 1)).astype(np.float32), spectra.shape).copy(),
        "FACVY": np.broadcast_to(rng.uniform(0.9, 1.1, size=(1, nlon, nlat, 1, 1)).astype(np.float32), spectra.shape).copy(),
        "FACTH": np.broadcast_to(rng.uniform(0.9, 1.1, size=(1, nlon, nlat, 1, 1)).astype(np.float32), spectra.shape).copy(),
        "FACK": np.broadcast_to(rng.uniform(0.9, 1.1, size=(1, nlon, nlat, 1, 1)).astype(np.float32), spectra.shape).copy(),
        "FDG": np.float32(1.0),
        "lat": np.broadcast_to(lat, spectra.shape).copy(),
        "freq": np.broadcast_to(freq, spectra.shape).copy(),
        "Cg": Cg,
        "wavenum": wavenum,
        "DTH": np.broadcast_to(np.full((1, 1, 1, ndir, 1), 2 * np.pi / ndir, dtype=np.float32), spectra.shape).copy(),
        "FULCR": False,
        "khf": 999.0,
        "m": 5.0,
    }

    return {
        "spectra": spectra,
        "depth": depth,
        "DdDx": DdDx,
        "DdDy": DdDy,
        "land_mask": land_mask,
        "dt": 3600.0,
        "metadata": metadata,
    }


class TestAnalyticalTendencies:
    @pytest.mark.consistency
    @pytest.mark.parametrize(
        ("name", "torch_factory", "jax_fn", "kwargs"),
        [
            ("X", lambda: TorchXTendency(flux_calculator=TorchQuickestFlux()), x_tendency, {"land_mask_key": "land_mask"}),
            ("Y", lambda: TorchYTendency(flux_calculator=TorchQuickestFlux()), y_tendency, {"land_mask_key": "land_mask"}),
            ("Theta", lambda: TorchThetaTendency(flux_calculator=TorchQuickestFlux(), dsdd_calculator=torch_dsdd), theta_tendency, {}),
            ("K", lambda: TorchKTendency(flux_calculator=TorchWavenumberFlux(), dsdd_calculator=torch_dsdd), k_tendency, {}),
        ],
    )
    def test_tendency_consistency(self, tendency_inputs, name, torch_factory, jax_fn, kwargs):
        torch_tendency = torch_factory()

        torch_kwargs = {
            "spectra": _to_torch(tendency_inputs["spectra"]),
            "dt": tendency_inputs["dt"],
            "metadata": {key: _to_torch(value) for key, value in tendency_inputs["metadata"].items()},
        }
        jax_kwargs = {
            "spectra": jnp.array(tendency_inputs["spectra"]),
            "dt": tendency_inputs["dt"],
            "metadata": {key: (value if isinstance(value, str) else jnp.array(value) if not np.isscalar(value) else value) for key, value in tendency_inputs["metadata"].items()},
        }

        if "land_mask_key" in kwargs:
            torch_kwargs["land_mask"] = _to_torch(tendency_inputs[kwargs["land_mask_key"]]).bool()
            jax_kwargs["land_mask"] = jnp.array(tendency_inputs[kwargs["land_mask_key"]])
        if name in {"Theta", "K"}:
            torch_kwargs.update(
                depth=_to_torch(tendency_inputs["depth"]),
                DdDx=_to_torch(tendency_inputs["DdDx"]),
                DdDy=_to_torch(tendency_inputs["DdDy"]),
            )
            jax_kwargs.update(
                depth=jnp.array(tendency_inputs["depth"]),
                DdDx=jnp.array(tendency_inputs["DdDx"]),
                DdDy=jnp.array(tendency_inputs["DdDy"]),
            )

        torch_out = torch_tendency(**torch_kwargs).detach().cpu().numpy()
        jax_out = np.asarray(jax_fn(**jax_kwargs))

        print(f"[{name}]Torch output mean: {torch_out.mean()}, JAX output mean: {jax_out.mean()}")
        print(f"[{name}]Torch output std: {torch_out.std()}, JAX output std: {jax_out.std()}")
        print(f"[{name}]Torch output max: {torch_out.max()}, JAX output max: {jax_out.max()}")
        print(f"[{name}]Torch output min: {torch_out.min()}, JAX output min: {jax_out.min()}")

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-5, rtol=1e-4)


class TestNeuralTendencies:
    @pytest.mark.consistency
    def test_neural_theta_tendency_consistency(self, tendency_inputs):
        torch_tendency = TorchNeuralThetaTendency(
            flux_calculator=TorchQuickestFlux(),
            dsdd_calculator=torch_dsdd,
        )
        network_fn = _jax_network_from_torch(torch_tendency.network)

        metadata_torch = {key: _to_torch(value) for key, value in tendency_inputs["metadata"].items()}
        metadata_jax = {
            key: (value if isinstance(value, str) else jnp.array(value) if not np.isscalar(value) else value)
            for key, value in tendency_inputs["metadata"].items()
        }

        torch_out = torch_tendency(
            spectra=_to_torch(tendency_inputs["spectra"]),
            dt=tendency_inputs["dt"],
            metadata=metadata_torch,
            depth=_to_torch(tendency_inputs["depth"]),
            DdDx=_to_torch(tendency_inputs["DdDx"]),
            DdDy=_to_torch(tendency_inputs["DdDy"]),
        ).detach().cpu().numpy()

        jax_out = np.asarray(
            neural_theta_tendency(
                spectra=jnp.array(tendency_inputs["spectra"]),
                dt=tendency_inputs["dt"],
                metadata=metadata_jax,
                depth=jnp.array(tendency_inputs["depth"]),
                DdDx=jnp.array(tendency_inputs["DdDx"]),
                DdDy=jnp.array(tendency_inputs["DdDy"]),
                network_fn=network_fn,
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-5, rtol=1e-4)

    @pytest.mark.consistency
    def test_sampling_neural_theta_tendency_consistency(self, tendency_inputs):
        torch.manual_seed(0)
        torch_tendency = TorchSamplingNeuralThetaTendency(
            flux_calculator=TorchQuickestFlux(),
            dsdd_calculator=torch_dsdd,
            sample_ratio=0.5,
            min_samples=1,
            num_intra_batch_block=3,
        )
        network_fn = _jax_network_from_torch(torch_tendency.network)

        metadata_torch = {key: _to_torch(value) for key, value in tendency_inputs["metadata"].items()}
        metadata_jax = {
            key: (value if isinstance(value, str) else jnp.array(value) if not np.isscalar(value) else value)
            for key, value in tendency_inputs["metadata"].items()
        }

        torch_out = torch_tendency(
            spectra=_to_torch(tendency_inputs["spectra"]),
            dt=tendency_inputs["dt"],
            metadata=metadata_torch,
            depth=_to_torch(tendency_inputs["depth"]),
            DdDx=_to_torch(tendency_inputs["DdDx"]),
            DdDy=_to_torch(tendency_inputs["DdDy"]),
        ).detach().cpu().numpy()

        jax_out = np.asarray(
            sampling_neural_theta_tendency(
                spectra=jnp.array(tendency_inputs["spectra"]),
                dt=tendency_inputs["dt"],
                metadata=metadata_jax,
                depth=jnp.array(tendency_inputs["depth"]),
                DdDx=jnp.array(tendency_inputs["DdDx"]),
                DdDy=jnp.array(tendency_inputs["DdDy"]),
                network_fn=network_fn,
                sample_ratio=0.5,
                min_samples=1,
                num_intra_batch_block=3,
                rng_key=jax.random.key(17),
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-5, rtol=1e-4)

    @pytest.mark.consistency
    def test_neural_k_tendency_consistency(self, tendency_inputs):
        torch_tendency = TorchNeuralKTendency(
            flux_calculator=TorchWavenumberFlux(),
            dsdd_calculator=torch_dsdd,
        )
        network_fn = _jax_network_from_torch(torch_tendency.network)

        metadata_torch = {key: _to_torch(value) for key, value in tendency_inputs["metadata"].items()}
        metadata_jax = {
            key: (value if isinstance(value, str) else jnp.array(value) if not np.isscalar(value) else value)
            for key, value in tendency_inputs["metadata"].items()
        }

        torch_out = torch_tendency(
            spectra=_to_torch(tendency_inputs["spectra"]),
            dt=tendency_inputs["dt"],
            metadata=metadata_torch,
            depth=_to_torch(tendency_inputs["depth"]),
            DdDx=_to_torch(tendency_inputs["DdDx"]),
            DdDy=_to_torch(tendency_inputs["DdDy"]),
        ).detach().cpu().numpy()

        jax_out = np.asarray(
            neural_k_tendency(
                spectra=jnp.array(tendency_inputs["spectra"]),
                dt=tendency_inputs["dt"],
                metadata=metadata_jax,
                depth=jnp.array(tendency_inputs["depth"]),
                DdDx=jnp.array(tendency_inputs["DdDx"]),
                DdDy=jnp.array(tendency_inputs["DdDy"]),
                network_fn=network_fn,
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-5, rtol=1e-4)

    @pytest.mark.consistency
    def test_sampling_neural_k_tendency_consistency(self, tendency_inputs):
        torch.manual_seed(0)
        torch_tendency = TorchSamplingNeuralKTendency(
            flux_calculator=TorchWavenumberFlux(),
            dsdd_calculator=torch_dsdd,
            sample_ratio=0.5,
            min_samples=1,
            num_intra_batch_block=3,
        )
        network_fn = _jax_network_from_torch(torch_tendency.network)

        metadata_torch = {key: _to_torch(value) for key, value in tendency_inputs["metadata"].items()}
        metadata_jax = {
            key: (value if isinstance(value, str) else jnp.array(value) if not np.isscalar(value) else value)
            for key, value in tendency_inputs["metadata"].items()
        }

        torch_out = torch_tendency(
            spectra=_to_torch(tendency_inputs["spectra"]),
            dt=tendency_inputs["dt"],
            metadata=metadata_torch,
            depth=_to_torch(tendency_inputs["depth"]),
            DdDx=_to_torch(tendency_inputs["DdDx"]),
            DdDy=_to_torch(tendency_inputs["DdDy"]),
        ).detach().cpu().numpy()

        jax_out = np.asarray(
            sampling_neural_k_tendency(
                spectra=jnp.array(tendency_inputs["spectra"]),
                dt=tendency_inputs["dt"],
                metadata=metadata_jax,
                depth=jnp.array(tendency_inputs["depth"]),
                DdDx=jnp.array(tendency_inputs["DdDx"]),
                DdDy=jnp.array(tendency_inputs["DdDy"]),
                network_fn=network_fn,
                sample_ratio=0.5,
                min_samples=1,
                num_intra_batch_block=3,
                rng_key=jax.random.key(19),
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-5, rtol=1e-4)


class TestTendencyJit:
    @pytest.mark.jit
    def test_jit_x_theta_k(self, tendency_inputs):
        metadata = {
            key: (value if isinstance(value, str) else jnp.array(value) if not np.isscalar(value) else value)
            for key, value in tendency_inputs["metadata"].items()
        }
        spectra = jnp.array(tendency_inputs["spectra"])
        land_mask = jnp.array(tendency_inputs["land_mask"])
        depth = jnp.array(tendency_inputs["depth"])
        DdDx = jnp.array(tendency_inputs["DdDx"])
        DdDy = jnp.array(tendency_inputs["DdDy"])

        x_fn = jax.jit(lambda spectra_arg, land_mask_arg: x_tendency(
            spectra=spectra_arg,
            dt=tendency_inputs["dt"],
            metadata=metadata,
            land_mask=land_mask_arg,
        ))
        theta_fn = jax.jit(lambda spectra_arg, depth_arg, DdDx_arg, DdDy_arg: theta_tendency(
            spectra=spectra_arg,
            dt=tendency_inputs["dt"],
            metadata=metadata,
            depth=depth_arg,
            DdDx=DdDx_arg,
            DdDy=DdDy_arg,
        ))
        k_fn = jax.jit(lambda spectra_arg, depth_arg, DdDx_arg, DdDy_arg: k_tendency(
            spectra=spectra_arg,
            dt=tendency_inputs["dt"],
            metadata=metadata,
            depth=depth_arg,
            DdDx=DdDx_arg,
            DdDy=DdDy_arg,
        ))

        x_out = x_fn(spectra, land_mask)
        theta_out = theta_fn(spectra, depth, DdDx, DdDy)
        k_out = k_fn(spectra, depth, DdDx, DdDy)

        assert x_out.shape == spectra.shape
        assert theta_out.shape == (spectra.shape[0], spectra.shape[1] - 2, spectra.shape[2] - 2, spectra.shape[3], spectra.shape[4])
        assert k_out.shape == theta_out.shape