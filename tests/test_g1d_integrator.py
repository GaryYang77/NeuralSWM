# -*- coding: utf-8 -*-
"""G1D integrator consistency tests: JAX vs PyTorch."""

import os
import sys
import time

import gin
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuralwave import architecture, decoders, embeddings, encoders, mappers, parameterizations, transforms
from physics_jax.boundary import apply_boundary_condition, update_absorb_boundary
from physics_jax.integrator import model_advance, simple_stot_integrator
from physics_jax.physics import compute_group_velocity, solve_wavenumber
from physics_jax.tendencies import k_tendency, theta_tendency, x_tendency, y_tendency
from tests.generate_torch_baseline import STANDARD_CONFIGS, config_short_name
from waden_hpc import boundary_process, flux_calculation, integrator, physics_calculation, tendencies
from waden_hpc.integrator import ModelAdvance as TorchModelAdvance
from waden_hpc.integrator import SimpleStotIntegrator as TorchSimpleStotIntegrator
from waden_hpc.physics_calculation import calculate_depth_dispersion_derivative as torch_dsdd
from waden_hpc.tendencies import (
    KTendency as TorchKTendency,
    ThetaTendency as TorchThetaTendency,
    XTendency as TorchXTendency,
    YTendency as TorchYTendency,
)


FIXTURES_DIR = os.path.join(PROJECT_ROOT, "tests", "fixtures")


def _to_torch(array):
    if isinstance(array, str):
        return array
    if np.isscalar(array):
        return array
    if isinstance(array, torch.Tensor):
        return array
    np_array = np.asarray(array)
    if np_array.dtype == np.bool_:
        return torch.tensor(np_array, dtype=torch.bool)
    return torch.tensor(np_array, dtype=torch.float32)


def _to_jax(value):
    if isinstance(value, str):
        return value
    if np.isscalar(value):
        return value
    return jnp.array(np.asarray(value))


def _metadata_to_jax(metadata):
    return {key: _to_jax(value) for key, value in metadata.items()}


def _metadata_to_torch(metadata):
    return {key: _to_torch(value) for key, value in metadata.items()}


def _build_torch_integrator():
    return TorchModelAdvance(
        x_tendency=TorchXTendency(flux_calculator=flux_calculation.QuickestFlux()),
        y_tendency=TorchYTendency(flux_calculator=flux_calculation.QuickestFlux()),
        th_tendency=TorchThetaTendency(
            flux_calculator=flux_calculation.QuickestFlux(),
            dsdd_calculator=torch_dsdd,
        ),
        k_tendency=TorchKTendency(
            flux_calculator=flux_calculation.WavenumberFlux(),
            dsdd_calculator=torch_dsdd,
        ),
        stot_advance=TorchSimpleStotIntegrator(),
        boundary_update_func=boundary_process.update_absorb_boundary,
        apply_boundary_func=boundary_process.apply_boundary_condition,
    )


def _run_jax_integrator(spectra, stot, depth, metadata, mask, boundary_condition):
    return model_advance(
        spectra=jnp.array(spectra),
        stot=jnp.array(stot),
        depth=jnp.array(depth),
        metadata=_metadata_to_jax(metadata),
        mask=jnp.array(mask),
        boundary_condition=jnp.array(boundary_condition),
        x_tendency_fn=x_tendency,
        y_tendency_fn=y_tendency,
        th_tendency_fn=theta_tendency,
        k_tendency_fn=k_tendency,
        stot_advance=simple_stot_integrator,
        boundary_update_func=update_absorb_boundary,
        apply_boundary_func=apply_boundary_condition,
    )


def _benchmark_integrators(integrator_inputs, num_warmup=2, num_runs=5):
    spectra_np = integrator_inputs["spectra"]
    stot_np = integrator_inputs["stot"]
    depth_np = integrator_inputs["depth"]
    metadata_np = integrator_inputs["metadata"]
    mask_np = integrator_inputs["mask"]
    boundary_np = integrator_inputs["boundary_condition"]

    torch_integrator = _build_torch_integrator()
    torch_inputs = {
        "spectra": _to_torch(spectra_np),
        "stot": _to_torch(stot_np),
        "depth": _to_torch(depth_np),
        "metadata": _metadata_to_torch(metadata_np),
        "mask": _to_torch(mask_np),
        "boundary_condition": _to_torch(boundary_np),
    }

    jax_metadata = _metadata_to_jax(metadata_np)
    jax_depth = jnp.array(depth_np)
    jax_mask = jnp.array(mask_np)
    jax_boundary = jnp.array(boundary_np)
    jax_spectra = jnp.array(spectra_np)
    jax_stot = jnp.array(stot_np)

    jitted_fn = jax.jit(
        lambda spectra, stot: model_advance(
            spectra=spectra,
            stot=stot,
            depth=jax_depth,
            metadata=jax_metadata,
            mask=jax_mask,
            boundary_condition=jax_boundary,
            x_tendency_fn=x_tendency,
            y_tendency_fn=y_tendency,
            th_tendency_fn=theta_tendency,
            k_tendency_fn=k_tendency,
            stot_advance=simple_stot_integrator,
            boundary_update_func=update_absorb_boundary,
            apply_boundary_func=apply_boundary_condition,
        )
    )

    with torch.no_grad():
        for _ in range(num_warmup):
            torch_integrator(**torch_inputs)

    for _ in range(num_warmup):
        _run_jax_integrator(spectra_np, stot_np, depth_np, metadata_np, mask_np, boundary_np).block_until_ready()

    compile_start = time.perf_counter()
    jitted_out = jitted_fn(jax_spectra, jax_stot)
    jitted_out.block_until_ready()
    jax_jit_first_run = time.perf_counter() - compile_start

    torch_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            torch_out = torch_integrator(**torch_inputs)
            torch_out.detach().cpu()
            torch_times.append(time.perf_counter() - start)

    jax_eager_times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        eager_out = _run_jax_integrator(spectra_np, stot_np, depth_np, metadata_np, mask_np, boundary_np)
        eager_out.block_until_ready()
        jax_eager_times.append(time.perf_counter() - start)

    jax_jit_times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        jitted_out = jitted_fn(jax_spectra, jax_stot)
        jitted_out.block_until_ready()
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


@pytest.fixture(scope="module")
def integrator_inputs():
    rng = np.random.default_rng(321)

    batch_size, nlon, nlat, ndir, nfreq = 2, 6, 5, 6, 5
    spectra = rng.uniform(0.0, 0.2, size=(batch_size, nlon, nlat, ndir, nfreq)).astype(np.float32)
    stot = rng.uniform(-0.05, 0.05, size=spectra.shape).astype(np.float32)
    boundary_condition = np.zeros_like(spectra, dtype=np.float32)
    boundary_condition[:, 0, :, :, :] = 0.015
    boundary_condition[:, -1, :, :, :] = 0.02
    boundary_condition[:, :, 0, :, :] = 0.01
    boundary_condition[:, :, -1, :, :] = 0.025

    depth = rng.uniform(15.0, 200.0, size=(batch_size, nlon, nlat, 1, 1)).astype(np.float32)
    depth[:, 0, 0, 0, 0] = 0.0
    depth[:, -1, -1, 0, 0] = 0.0
    mask = (depth[..., 0, 0] > 0).astype(np.bool_)

    freq = np.linspace(0.05, 0.25, nfreq, dtype=np.float32).reshape(1, 1, 1, 1, nfreq)
    theta = np.linspace(-np.pi, np.pi, ndir, endpoint=False, dtype=np.float32).reshape(1, 1, 1, ndir, 1)
    lat = np.linspace(-0.55, 0.55, nlat, dtype=np.float32).reshape(1, 1, nlat, 1, 1)
    lat = np.broadcast_to(lat, (batch_size, nlon, nlat, 1, 1)).copy()
    cos_lat = np.cos(lat).astype(np.float32)

    wavenum = np.asarray(solve_wavenumber(jnp.array(freq), jnp.array(depth)))
    Cg = np.asarray(compute_group_velocity(jnp.array(freq), jnp.array(wavenum), jnp.array(depth)))
    land_mask = (depth > 0).astype(np.float32)
    wavenum = np.where(land_mask, wavenum, 0.0)
    Cg = np.where(land_mask, Cg, 0.0)
    wavenum = np.broadcast_to(wavenum, spectra.shape).copy()
    Cg = np.broadcast_to(Cg, spectra.shape).copy()

    metadata = {
        "coordinate_type": "Spherical",
        "gravity": 9.806,
        "dt_global": 3600,
        "dt_x": 1800,
        "dt_y": 1200,
        "dt_th": 900,
        "dt_k": 1800,
        "dt_stot": 600,
        "yfirst": True,
        "FACHFA": np.broadcast_to(rng.uniform(0.8, 1.2, size=(batch_size, nlon, nlat, 1, 1)).astype(np.float32), spectra.shape).copy(),
        "Dlon": np.full((1, nlon, nlat, 1, 1), 0.01, dtype=np.float32),
        "Dlat": np.full((1, nlon, nlat, 1, 1), 0.01, dtype=np.float32),
        "r_earth": np.float32(6_371_000.0),
        "cosLAT": np.broadcast_to(cos_lat, spectra.shape).copy(),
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
        "stot": stot,
        "depth": depth,
        "mask": mask,
        "boundary_condition": boundary_condition,
        "metadata": metadata,
    }


@pytest.fixture(scope="module")
def baseline_inputs():
    shared = np.load(os.path.join(FIXTURES_DIR, "shared_inputs.npz"))
    return {key: shared[key] for key in shared.files}


class TestIntegratorConsistency:
    @pytest.mark.consistency
    def test_integrator_single_step_consistency(self, integrator_inputs):
        torch_integrator = _build_torch_integrator()

        torch_out = torch_integrator(
            spectra=_to_torch(integrator_inputs["spectra"]),
            stot=_to_torch(integrator_inputs["stot"]),
            depth=_to_torch(integrator_inputs["depth"]),
            metadata=_metadata_to_torch(integrator_inputs["metadata"]),
            mask=_to_torch(integrator_inputs["mask"]),
            boundary_condition=_to_torch(integrator_inputs["boundary_condition"]),
        ).detach().cpu().numpy()

        jax_out = np.asarray(
            _run_jax_integrator(
                integrator_inputs["spectra"],
                integrator_inputs["stot"],
                integrator_inputs["depth"],
                integrator_inputs["metadata"],
                integrator_inputs["mask"],
                integrator_inputs["boundary_condition"],
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-4, rtol=1e-3)

    @pytest.mark.consistency
    def test_integrator_multi_step_consistency(self, integrator_inputs):
        torch_integrator = _build_torch_integrator()
        torch_state = _to_torch(integrator_inputs["spectra"])
        jax_state = jnp.array(integrator_inputs["spectra"])

        for step in range(10):
            torch_state = torch_integrator(
                spectra=torch_state,
                stot=_to_torch(integrator_inputs["stot"]),
                depth=_to_torch(integrator_inputs["depth"]),
                metadata=_metadata_to_torch(integrator_inputs["metadata"]),
                mask=_to_torch(integrator_inputs["mask"]),
                boundary_condition=_to_torch(integrator_inputs["boundary_condition"]),
            )
            jax_state = _run_jax_integrator(
                np.asarray(jax_state),
                integrator_inputs["stot"],
                integrator_inputs["depth"],
                integrator_inputs["metadata"],
                integrator_inputs["mask"],
                integrator_inputs["boundary_condition"],
            )
            np.testing.assert_allclose(np.asarray(jax_state), torch_state.detach().cpu().numpy(), atol=1e-3 * (step + 1), rtol=1e-3)

    @pytest.mark.consistency
    def test_integrator_boundary_behavior(self, integrator_inputs):
        zero_stot = np.zeros_like(integrator_inputs["stot"], dtype=np.float32)
        torch_integrator = _build_torch_integrator()

        torch_out = torch_integrator(
            spectra=_to_torch(integrator_inputs["spectra"]),
            stot=_to_torch(zero_stot),
            depth=_to_torch(integrator_inputs["depth"]),
            metadata=_metadata_to_torch(integrator_inputs["metadata"]),
            mask=_to_torch(integrator_inputs["mask"]),
            boundary_condition=_to_torch(integrator_inputs["boundary_condition"]),
        ).detach().cpu().numpy()

        jax_out = np.asarray(
            _run_jax_integrator(
                integrator_inputs["spectra"],
                zero_stot,
                integrator_inputs["depth"],
                integrator_inputs["metadata"],
                integrator_inputs["mask"],
                integrator_inputs["boundary_condition"],
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-4, rtol=1e-3)
        np.testing.assert_allclose(jax_out[:, 0, :, :, :], integrator_inputs["boundary_condition"][:, 0, :, :, :], atol=1e-6)

    @pytest.mark.consistency
    @pytest.mark.parametrize("config_path", STANDARD_CONFIGS)
    def test_integrator_all_configs(self, baseline_inputs, config_path):
        config_name = config_short_name(config_path)
        baseline = np.load(os.path.join(FIXTURES_DIR, f"{config_name}_baseline.npz"))

        gin.clear_config()
        gin.parse_config_file(os.path.join(PROJECT_ROOT, config_path))
        model = architecture.ModelArchitecture().to(torch.device("cpu"))
        model.set_wave_environment(
            torch.from_numpy(baseline_inputs["lon"]),
            torch.from_numpy(baseline_inputs["lat"]),
            torch.from_numpy(baseline_inputs["theta"]),
            torch.from_numpy(baseline_inputs["freq"]),
        )

        metadata_torch = dict(model.metadata)
        metadata_torch["wavenum"] = _to_torch(baseline["wavenum"])
        metadata_torch["Cg"] = _to_torch(baseline["group_velocity"])

        torch_out = model.integrator(
            spectra=_to_torch(baseline["enhanced_spectra"]),
            stot=_to_torch(baseline["stot"]),
            depth=_to_torch(baseline_inputs["depth"]).unsqueeze(-1).unsqueeze(-1),
            metadata=metadata_torch,
            mask=_to_torch(baseline_inputs["mask"]),
            boundary_condition=_to_torch(baseline_inputs["boundary_condition"]),
        ).detach().cpu().numpy()

        metadata_jax = {}
        for key, value in metadata_torch.items():
            if isinstance(value, torch.Tensor):
                metadata_jax[key] = value.detach().cpu().numpy()
            else:
                metadata_jax[key] = value

        jax_out = np.asarray(
            _run_jax_integrator(
                baseline["enhanced_spectra"],
                baseline["stot"],
                baseline_inputs["depth"][..., None, None],
                metadata_jax,
                baseline_inputs["mask"],
                baseline_inputs["boundary_condition"],
            )
        )

        np.testing.assert_allclose(jax_out, torch_out, atol=1e-4, rtol=1e-3)


class TestIntegratorJitAndGrad:
    @pytest.mark.jit
    def test_model_advance_jit(self, integrator_inputs):
        metadata = _metadata_to_jax(integrator_inputs["metadata"])
        depth = jnp.array(integrator_inputs["depth"])
        mask = jnp.array(integrator_inputs["mask"])
        boundary_condition = jnp.array(integrator_inputs["boundary_condition"])
        fn = jax.jit(
            lambda spectra, stot: model_advance(
                spectra=spectra,
                stot=stot,
                depth=depth,
                metadata=metadata,
                mask=mask,
                boundary_condition=boundary_condition,
                x_tendency_fn=x_tendency,
                y_tendency_fn=y_tendency,
                th_tendency_fn=theta_tendency,
                k_tendency_fn=k_tendency,
                stot_advance=simple_stot_integrator,
                boundary_update_func=update_absorb_boundary,
                apply_boundary_func=apply_boundary_condition,
            )
        )
        out = fn(jnp.array(integrator_inputs["spectra"]), jnp.array(integrator_inputs["stot"]))
        assert out.shape == integrator_inputs["spectra"].shape

    @pytest.mark.grad
    def test_model_advance_grad(self, integrator_inputs):
        metadata = _metadata_to_jax(integrator_inputs["metadata"])
        depth = jnp.array(integrator_inputs["depth"])
        mask = jnp.array(integrator_inputs["mask"])
        boundary_condition = jnp.array(integrator_inputs["boundary_condition"])

        def loss_fn(spectra, stot):
            output = model_advance(
                spectra=spectra,
                stot=stot,
                depth=depth,
                metadata=metadata,
                mask=mask,
                boundary_condition=boundary_condition,
                x_tendency_fn=x_tendency,
                y_tendency_fn=y_tendency,
                th_tendency_fn=theta_tendency,
                k_tendency_fn=k_tendency,
                stot_advance=simple_stot_integrator,
                boundary_update_func=update_absorb_boundary,
                apply_boundary_func=apply_boundary_condition,
            )
            return jnp.mean(output ** 2)

        grad_spectra, grad_stot = jax.grad(loss_fn, argnums=(0, 1))(
            jnp.array(integrator_inputs["spectra"]),
            jnp.array(integrator_inputs["stot"]),
        )

        print(f"grad_spectra.mean: {grad_spectra.mean()}, grad_spectra.std: {grad_spectra.std()}")
        print(f"grad_stot.mean: {grad_stot.mean()}, grad_stot.std: {grad_stot.std()}")

        assert grad_spectra.shape == integrator_inputs["spectra"].shape
        assert grad_stot.shape == integrator_inputs["stot"].shape
        assert jnp.all(jnp.isfinite(grad_spectra))
        assert jnp.all(jnp.isfinite(grad_stot))


class TestIntegratorTiming:
    @pytest.mark.slow
    def test_integrator_timing_comparison(self, integrator_inputs):
        timings = _benchmark_integrators(integrator_inputs)

        print("\nIntegrator timing comparison (seconds)")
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