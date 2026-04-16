# -*- coding: utf-8 -*-
"""Gate 3 end-to-end consistency tests for NeuralWave JAX."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from networks import MLP as TorchMLP
from networks import UNet as TorchUNet
from neuralwave import decoders as torch_decoders
from neuralwave import embeddings as torch_embeddings
from neuralwave import encoders as torch_encoders
from neuralwave import mappers as torch_mappers
from neuralwave import parameterizations as torch_parameterizations
from neuralwave import transforms as torch_transforms
from neuralwave.architecture import ModelArchitecture as TorchModelArchitecture
from neuralwave_jax.architecture import build_standard_jax_model, convert_torch_model_to_jax
from physics_jax.physics import compute_group_velocity, solve_wavenumber
from waden_hpc.boundary_process import apply_boundary_condition as torch_apply_boundary_condition
from waden_hpc.boundary_process import update_absorb_boundary as torch_update_absorb_boundary
from waden_hpc.flux_calculation import QuickestFlux as TorchQuickestFlux
from waden_hpc.flux_calculation import WavenumberFlux as TorchWavenumberFlux
from waden_hpc.integrator import ModelAdvance as TorchModelAdvance
from waden_hpc.integrator import SimpleStotIntegrator as TorchSimpleStotIntegrator
from waden_hpc.physics_calculation import GroupVelocityCalculator as TorchGroupVelocityCalculator
from waden_hpc.physics_calculation import WaveNumSolver as TorchWaveNumSolver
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


FIXTURES_DIR = Path(PROJECT_ROOT) / "tests" / "fixtures"


def _load_baseline(config_name: str):
    return np.load(FIXTURES_DIR / f"{config_name}_baseline.npz")


def _make_environments(baseline):
    depth = baseline["depth"].astype(np.float32)
    return {
        "depth": depth,
        "bathymetry": depth[..., None, None],
        "wind_u": baseline["wind_u"].astype(np.float32),
        "wind_v": baseline["wind_v"].astype(np.float32),
    }


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _block_until_ready(value):
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    return value


def _benchmark_models(torch_forward, jax_eager_forward, jax_jit_forward, *, num_warmup=2, num_runs=5):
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


def _set_wave_environment(model, baseline):
    lon = baseline["lon"].astype(np.float32)
    lat = baseline["lat"].astype(np.float32)
    theta = baseline["theta"].astype(np.float32)
    freq = baseline["freq"].astype(np.float32)
    if isinstance(model, torch.nn.Module):
        model.set_wave_environment(
            torch.from_numpy(lon),
            torch.from_numpy(lat),
            torch.from_numpy(theta),
            torch.from_numpy(freq),
        )
    else:
        model.set_wave_environment(lon, lat, theta, freq)
    return model


def _make_torch_feature_generators():
    return {
        "wind": torch_embeddings.WindEmbeddings(spec_shape=(24, 30)),
        "sdn": torch_embeddings.SdnEmbeddings2(spec_shape=(24, 30)),
        "wwInter": torch_embeddings.WwInterEmbeddings(spec_shape=(24, 30)),
    }


def _build_torch_integrator(tendency_kind: str):
    x_tendency = TorchXTendency(flux_calculator=TorchQuickestFlux())
    y_tendency = TorchYTendency(flux_calculator=TorchQuickestFlux())
    if tendency_kind == "neural":
        th_tendency = TorchNeuralThetaTendency(
            flux_calculator=TorchQuickestFlux(),
            dsdd_calculator=torch_dsdd,
        )
        k_tendency = TorchNeuralKTendency(
            flux_calculator=TorchWavenumberFlux(),
            dsdd_calculator=torch_dsdd,
        )
    elif tendency_kind == "sampling_neural":
        th_tendency = TorchSamplingNeuralThetaTendency(
            flux_calculator=TorchQuickestFlux(),
            dsdd_calculator=torch_dsdd,
            sample_ratio=0.5,
            min_samples=1,
            num_intra_batch_block=20,
        )
        k_tendency = TorchSamplingNeuralKTendency(
            flux_calculator=TorchWavenumberFlux(),
            dsdd_calculator=torch_dsdd,
            sample_ratio=0.5,
            min_samples=1,
            num_intra_batch_block=20,
        )
    else:
        th_tendency = TorchThetaTendency(
            flux_calculator=TorchQuickestFlux(),
            dsdd_calculator=torch_dsdd,
        )
        k_tendency = TorchKTendency(
            flux_calculator=TorchWavenumberFlux(),
            dsdd_calculator=torch_dsdd,
        )

    return TorchModelAdvance(
        x_tendency=x_tendency,
        y_tendency=y_tendency,
        th_tendency=th_tendency,
        k_tendency=k_tendency,
        stot_advance=TorchSimpleStotIntegrator(),
        boundary_update_func=torch_update_absorb_boundary,
        apply_boundary_func=torch_apply_boundary_condition,
    )


def _build_torch_model(config_name: str):
    encoder = torch_encoders.BaseEncoder(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
    )
    decoder = torch_decoders.BaseDecoder(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
    )

    metadata = build_standard_jax_model(config_name).config

    if config_name == "default_config":
        parameterization = torch_parameterizations.BaseParameterization()
        integrator = _build_torch_integrator("analytic")
    elif config_name == "model_unetParam_c5":
        parameterization = torch_parameterizations.UNetParameterization(
            spectra_entransform=torch_transforms.BaseEnTransform(),
            spectra_detransform=torch_transforms.BaseDeTransform(),
            spectra_mapper=torch_mappers.BaseSpecMapper(),
            spatial_mapper=torch_mappers.BaseSpatialMapper(),
            feature_generators=_make_torch_feature_generators(),
            unet=TorchUNet(in_channels=4, out_channels=1, base_channels=4, depth=4, bilinear=True),
            spec_shape=(24, 30),
        )
        integrator = _build_torch_integrator("analytic")
    elif config_name == "model_unetParam_c5_sampling":
        parameterization = torch_parameterizations.SamplingUNetParameterization(
            spectra_entransform=torch_transforms.BaseEnTransform(),
            spectra_detransform=torch_transforms.BaseDeTransform(),
            spectra_mapper=torch_mappers.BaseSpecMapper(),
            spatial_mapper=torch_mappers.BaseSpatialMapper(),
            feature_generators=_make_torch_feature_generators(),
            unet=TorchUNet(in_channels=4, out_channels=1, base_channels=4, depth=4, bilinear=True),
            spec_shape=(24, 30),
            sample_ratio=1,
            min_samples=1,
            num_intra_batch_block=25,
        )
        integrator = _build_torch_integrator("analytic")
    elif config_name == "model_mlpParam_c5_sdnEmb2_NNTend":
        parameterization = torch_parameterizations.MLPParameterization(
            spectra_entransform=torch_transforms.BaseEnTransform(),
            spectra_detransform=torch_transforms.BaseDeTransform(),
            spectra_mapper=torch_mappers.BaseSpecMapper(),
            spatial_mapper=torch_mappers.BaseSpatialMapper(),
            feature_generators=_make_torch_feature_generators(),
            mlp_input_dim=2880,
        )
        integrator = _build_torch_integrator("neural")
    elif config_name == "model_mlpParam_c5_sdnEmb2_NNTend_sampling":
        parameterization = torch_parameterizations.SamplingMLPParameterization(
            spectra_entransform=torch_transforms.BaseEnTransform(),
            spectra_detransform=torch_transforms.BaseDeTransform(),
            spectra_mapper=torch_mappers.BaseSpecMapper(),
            spatial_mapper=torch_mappers.BaseSpatialMapper(),
            feature_generators=_make_torch_feature_generators(),
            mlp_input_dim=2880,
            sample_ratio=0.5,
            min_samples=1,
            num_intra_batch_block=20,
        )
        integrator = _build_torch_integrator("sampling_neural")
    else:
        raise KeyError(f"Unsupported config: {config_name}")

    return TorchModelArchitecture(
        config=metadata,
        encoder=encoder,
        parameterization=parameterization,
        integrator=integrator,
        decoder=decoder,
        wavenum_solver=TorchWaveNumSolver(max_iter=50, tol=1e-6),
        group_velocity_calculator=TorchGroupVelocityCalculator(method="standard"),
        boundary_processor=torch_update_absorb_boundary,
        apply_boundary_func=torch_apply_boundary_condition,
    )


def _make_model_inputs(baseline):
    return {
        "spectra": jnp.asarray(baseline["spectra_input"], dtype=jnp.float32),
        "torch_spectra": torch.from_numpy(baseline["spectra_input"].astype(np.float32)),
        "environments": _make_environments(baseline),
        "torch_environments": {
            "depth": torch.from_numpy(baseline["depth"].astype(np.float32)),
            "bathymetry": torch.from_numpy(baseline["depth"].astype(np.float32))[..., None, None],
            "wind_u": torch.from_numpy(baseline["wind_u"].astype(np.float32)),
            "wind_v": torch.from_numpy(baseline["wind_v"].astype(np.float32)),
        },
        "mask": jnp.asarray(baseline["mask"], dtype=bool),
        "torch_mask": torch.from_numpy(baseline["mask"].astype(bool)),
        "boundary": jnp.asarray(baseline["boundary_condition"], dtype=jnp.float32),
        "torch_boundary": torch.from_numpy(baseline["boundary_condition"].astype(np.float32)),
    }


@pytest.mark.consistency
@pytest.mark.parametrize(
    "config_name",
    [
        "default_config",
        "model_unetParam_c5",
        "model_unetParam_c5_sampling",
        "model_mlpParam_c5_sdnEmb2_NNTend",
        "model_mlpParam_c5_sdnEmb2_NNTend_sampling",
    ],
)
def test_full_model_forward_consistency(config_name):
    baseline = _load_baseline(config_name)
    torch.manual_seed(42)

    torch_model = _build_torch_model(config_name)
    _set_wave_environment(torch_model, baseline)

    jax_model = build_standard_jax_model(config_name, rng_seed=0)
    _set_wave_environment(jax_model, baseline)
    convert_torch_model_to_jax(torch_model, jax_model)
    jax_model.parameterization.use_running_average = True

    spectra = jnp.asarray(baseline["spectra_input"], dtype=jnp.float32)
    environments = _make_environments(baseline)
    mask = jnp.asarray(baseline["mask"], dtype=bool)
    boundary = jnp.asarray(baseline["boundary_condition"], dtype=jnp.float32)

    jax_output = jax_model(spectra, environments, mask, boundary)
    np.testing.assert_allclose(np.asarray(jax_output), baseline["output_spectra"], atol=1e-3, rtol=1e-3)


@pytest.mark.jit
@pytest.mark.consistency
@pytest.mark.parametrize(
    "config_name",
    [
        "default_config",
        "model_unetParam_c5",
        "model_unetParam_c5_sampling",
        "model_mlpParam_c5_sdnEmb2_NNTend",
        "model_mlpParam_c5_sdnEmb2_NNTend_sampling",
    ],
)
def test_full_model_jit_consistency(config_name):
    baseline = _load_baseline(config_name)
    torch.manual_seed(42)

    jax_model = build_standard_jax_model(config_name, rng_seed=0)
    _set_wave_environment(jax_model, baseline)
    torch_model = _build_torch_model(config_name)
    _set_wave_environment(torch_model, baseline)
    convert_torch_model_to_jax(torch_model, jax_model)
    jax_model.parameterization.use_running_average = True

    inputs = _make_model_inputs(baseline)

    jitted_model = nnx.jit(jax_model)
    eager_output = jax_model(inputs["spectra"], inputs["environments"], inputs["mask"], inputs["boundary"])
    jitted_output = jitted_model(inputs["spectra"], inputs["environments"], inputs["mask"], inputs["boundary"])

    np.testing.assert_allclose(np.asarray(jitted_output), np.asarray(eager_output), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(jitted_output), baseline["output_spectra"], atol=1e-3, rtol=1e-3)


@pytest.mark.jit
def test_full_model_jit_compilable():
    config_name = "model_unetParam_c5"
    baseline = _load_baseline(config_name)
    torch.manual_seed(42)

    torch_model = _build_torch_model(config_name)
    _set_wave_environment(torch_model, baseline)

    jax_model = build_standard_jax_model(config_name, rng_seed=0)
    _set_wave_environment(jax_model, baseline)
    convert_torch_model_to_jax(torch_model, jax_model)
    jax_model.parameterization.use_running_average = True

    inputs = _make_model_inputs(baseline)

    jitted_model = nnx.jit(jax_model)
    output = jitted_model(inputs["spectra"], inputs["environments"], inputs["mask"], inputs["boundary"])
    assert output.shape == baseline["output_spectra"].shape


@pytest.mark.grad
def test_full_model_gradients():
    config_name = "model_unetParam_c5"
    baseline = _load_baseline(config_name)
    torch.manual_seed(42)

    torch_model = _build_torch_model(config_name)
    _set_wave_environment(torch_model, baseline)

    jax_model = build_standard_jax_model(config_name, rng_seed=0)
    _set_wave_environment(jax_model, baseline)
    convert_torch_model_to_jax(torch_model, jax_model)

    spectra = jnp.asarray(baseline["spectra_input"], dtype=jnp.float32)
    environments = _make_environments(baseline)
    mask = jnp.asarray(baseline["mask"], dtype=bool)
    boundary = jnp.asarray(baseline["boundary_condition"], dtype=jnp.float32)
    target = jnp.asarray(baseline["output_spectra"], dtype=jnp.float32)

    def loss_fn(model):
        pred = model(spectra, environments, mask, boundary)
        return jnp.mean((pred - target) ** 2)

    grads = nnx.grad(loss_fn)(jax_model)
    leaves = jax.tree_util.tree_leaves(grads)
    assert leaves
    assert any(leaf is not None and jnp.any(jnp.isfinite(leaf)) for leaf in leaves if hasattr(leaf, "shape"))


@pytest.mark.slow
@pytest.mark.parametrize(
    "config_name",
    [
        "model_unetParam_c5",
        "model_mlpParam_c5_sdnEmb2_NNTend",
    ],
)
def test_full_model_timing_comparison(config_name):
    baseline = _load_baseline(config_name)
    torch.manual_seed(42)

    torch_model = _build_torch_model(config_name)
    torch_model.eval()
    _set_wave_environment(torch_model, baseline)

    jax_model = build_standard_jax_model(config_name, rng_seed=0)
    _set_wave_environment(jax_model, baseline)
    convert_torch_model_to_jax(torch_model, jax_model)
    jax_model.parameterization.use_running_average = True

    inputs = _make_model_inputs(baseline)
    jitted_model = nnx.jit(jax_model)

    timings = _benchmark_models(
        torch_forward=lambda: torch_model(
            inputs["torch_spectra"],
            inputs["torch_environments"],
            inputs["torch_mask"],
            inputs["torch_boundary"],
        ),
        jax_eager_forward=lambda: jax_model(
            inputs["spectra"],
            inputs["environments"],
            inputs["mask"],
            inputs["boundary"],
        ),
        jax_jit_forward=lambda: jitted_model(
            inputs["spectra"],
            inputs["environments"],
            inputs["mask"],
            inputs["boundary"],
        ),
    )

    print(f"\nFull model timing comparison for {config_name} (seconds)")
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