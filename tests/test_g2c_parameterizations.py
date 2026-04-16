# -*- coding: utf-8 -*-
"""G2C parameterization consistency tests: JAX vs PyTorch."""

import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from networks import UNet as TorchUNet
from networks_jax import UNet as JaxUNet
from neuralwave import embeddings as torch_embeddings
from neuralwave import mappers as torch_mappers
from neuralwave import parameterizations as torch_parameterizations
from neuralwave import transforms as torch_transforms
from neuralwave_jax import embeddings as jax_embeddings
from neuralwave_jax.mappers import BaseSpatialMapper as JaxBaseSpatialMapper
from neuralwave_jax.mappers import BaseSpecMapper as JaxBaseSpecMapper
from neuralwave_jax.parameterizations import (
    MLPParameterization as JaxMLPParameterization,
    SamplingMLPParameterization as JaxSamplingMLPParameterization,
    SamplingUNetParameterization as JaxSamplingUNetParameterization,
    UNetParameterization as JaxUNetParameterization,
    _as_array,
    convert_torch_parameterization_to_jax,
)
from neuralwave_jax.transforms import BaseDeTransform as JaxBaseDeTransform
from neuralwave_jax.transforms import BaseEnTransform as JaxBaseEnTransform


SPEC_SHAPE = (24, 30)
MLP_FEATURE_NAMES = ("wind", "wwInter", "sdn")
UNET_FEATURE_NAMES = ("wind", "wwInter", "sdn")

# Stub is used to simulate the behavior of the model for testing purposes, 
# without relying on the actual model implementations.
class _TorchModelStub:
    def __init__(self, metadata):
        self.metadata = metadata

    def wavenum_solver(self, freq, depth, metadata):
        del metadata
        return freq + 0.01 * depth

    def group_velocity_calculator(self, freq, wavenum, depth):
        del freq
        return wavenum + 0.05 * depth


class _JaxModelStub:
    def __init__(self, metadata):
        self.metadata = metadata

    def wavenum_solver(self, freq, depth, metadata):
        del metadata
        return freq + 0.01 * depth

    def group_velocity_calculator(self, freq, wavenum, depth):
        del freq
        return wavenum + 0.05 * depth


def _make_core_inputs(batch_size=2, height=4, width=5, spec_shape=SPEC_SHAPE):
    rng = np.random.default_rng(42)
    spectra = rng.uniform(0.0, 1.0, size=(batch_size, height, width, spec_shape[0], spec_shape[1])).astype(np.float32)
    depth = rng.uniform(0.0, 500.0, size=(batch_size, height, width)).astype(np.float32)
    depth[0, 0, 0] = 0.0
    if batch_size > 1:
        depth[1, -1, -1] = 0.0

    wind_u = rng.normal(0.0, 5.0, size=(batch_size, height, width)).astype(np.float32)
    wind_v = rng.normal(0.0, 5.0, size=(batch_size, height, width)).astype(np.float32)
    mask = (depth > 0).astype(np.float32)

    theta = np.linspace(0.0, 2.0 * np.pi, spec_shape[0], endpoint=False, dtype=np.float32).reshape(1, 1, 1, spec_shape[0], 1)
    freq = np.linspace(0.05, 0.5, spec_shape[1], dtype=np.float32).reshape(1, 1, 1, 1, spec_shape[1])
    dfreq = np.linspace(0.01, 0.03, spec_shape[1], dtype=np.float32)
    wavenum = freq + 0.01 * depth[..., None, None]
    cg = wavenum + 0.05 * depth[..., None, None]

    metadata_np = {
        "theta": theta,
        "freq": freq,
        "DFreq": dfreq,
        "Dlon": np.float32(0.25),
        "Dlat": np.float32(0.5),
        "wavenum": wavenum.astype(np.float32),
        "Cg": cg.astype(np.float32),
    }
    environ_np = {
        "wind_u": wind_u,
        "wind_v": wind_v,
        "depth": depth,
        "bathymetry": depth[..., None, None],
    }

    torch_metadata = {
        key: torch.tensor(value) if isinstance(value, np.ndarray) else value
        for key, value in metadata_np.items()
    }
    torch_environ = {
        key: torch.tensor(value)
        for key, value in environ_np.items()
    }
    jax_metadata = dict(metadata_np)
    jax_environ = dict(environ_np)

    return {
        "spectra_np": spectra,
        "mask_np": mask,
        "torch_spectra": torch.tensor(spectra),
        "jax_spectra": jnp.asarray(spectra),
        "torch_mask": torch.tensor(mask),
        "jax_mask": jnp.asarray(mask),
        "torch_environ": torch_environ,
        "jax_environ": jax_environ,
        "torch_metadata": torch_metadata,
        "jax_metadata": jax_metadata,
    }


def _make_feature_generators(names):
    torch_generators = {}
    jax_generators = {}
    for name in names:
        if name == "wind":
            torch_generators[name] = torch_embeddings.WindEmbeddings(spec_shape=SPEC_SHAPE)
            jax_generators[name] = jax_embeddings.create_feature_generator("WindEmbeddings", spec_shape=SPEC_SHAPE)
        elif name == "wwInter":
            torch_generators[name] = torch_embeddings.WwInterEmbeddings(spec_shape=SPEC_SHAPE)
            jax_generators[name] = jax_embeddings.create_feature_generator("WwInterEmbeddings", spec_shape=SPEC_SHAPE)
        elif name == "sdn":
            torch_generators[name] = torch_embeddings.SdnEmbeddings2(spec_shape=SPEC_SHAPE)
            jax_generators[name] = jax_embeddings.create_feature_generator("SdnEmbeddings2", spec_shape=SPEC_SHAPE)
        else:
            raise KeyError(f"Unsupported feature generator: {name}")
    return torch_generators, jax_generators


def _make_torch_loader(batch_count=2, batch_size=2, height=3, width=4):
    rng = np.random.default_rng(7)
    loader = []
    for _ in range(batch_count):
        spec_ini = rng.uniform(0.0, 1.0, size=(batch_size, 1, height, width, SPEC_SHAPE[0], SPEC_SHAPE[1])).astype(np.float32)
        bathy = rng.uniform(0.0, 500.0, size=(batch_size, 1, height, width, 1)).astype(np.float32)
        bathy[:, :, 0, 0, 0] = 0.0
        forcings = rng.normal(0.0, 3.0, size=(batch_size, 1, height, width, 3)).astype(np.float32)
        mask = (bathy > 0).astype(np.float32)
        spec_label = np.zeros((batch_size, 1, height, width, SPEC_SHAPE[0], SPEC_SHAPE[1]), dtype=np.float32)
        sparse_mask = np.zeros_like(mask)
        extra = np.zeros((batch_size,), dtype=np.float32)
        loader.append(
            (
                torch.tensor(spec_ini),
                torch.tensor(forcings),
                torch.tensor(bathy),
                torch.tensor(spec_label),
                torch.tensor(mask),
                torch.tensor(sparse_mask),
                torch.tensor(extra),
            )
        )
    return loader


def _make_stub_metadata(spec_shape=SPEC_SHAPE):
    theta = np.linspace(0.0, 2.0 * np.pi, spec_shape[0], endpoint=False, dtype=np.float32).reshape(1, 1, 1, spec_shape[0], 1)
    freq = np.linspace(0.05, 0.5, spec_shape[1], dtype=np.float32).reshape(1, 1, 1, 1, spec_shape[1])
    return {
        "theta": theta,
        "freq": freq,
        "DFreq": np.linspace(0.01, 0.03, spec_shape[1], dtype=np.float32),
        "Dlon": np.float32(0.25),
        "Dlat": np.float32(0.5),
    }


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


@pytest.mark.consistency
def test_as_array_accepts_torch_tensor():
    torch_value = torch.randn(2, 3, 4, requires_grad=True)
    jax_value = _as_array(torch_value)
    np.testing.assert_allclose(np.asarray(jax_value), torch_value.detach().cpu().numpy(), atol=0.0, rtol=0.0)


@pytest.mark.consistency
def test_mlp_parameterization_consistency():
    torch.manual_seed(0)
    inputs = _make_core_inputs()
    torch_generators, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)

    torch_module = torch_parameterizations.MLPParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        mlp_input_dim=2880,
    )
    jax_module = JaxMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
        rngs=nnx.Rngs(0),
    )
    convert_torch_parameterization_to_jax(torch_module, jax_module)

    with torch.no_grad():
        torch_out = torch_module(
            inputs["torch_spectra"],
            inputs["torch_environ"],
            inputs["torch_metadata"],
            inputs["torch_mask"],
        )

    jax_out = jax_module(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
    )

    np.testing.assert_allclose(np.asarray(jax_out), _to_numpy(torch_out), atol=1e-5, rtol=1e-5)


@pytest.mark.consistency
def test_sampling_mlp_parameterization_consistency_when_sampling_all_points():
    torch.manual_seed(0)
    inputs = _make_core_inputs()
    torch_generators, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)

    torch_module = torch_parameterizations.SamplingMLPParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        mlp_input_dim=2880,
        sample_ratio=1.0,
        min_samples=1,
        num_intra_batch_block=3,
    )
    jax_module = JaxSamplingMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
        sample_ratio=1.0,
        min_samples=1,
        num_intra_batch_block=3,
        rngs=nnx.Rngs(0),
    )
    convert_torch_parameterization_to_jax(torch_module, jax_module)

    with torch.no_grad():
        torch_out = torch_module(
            inputs["torch_spectra"],
            inputs["torch_environ"],
            inputs["torch_metadata"],
            inputs["torch_mask"],
        )

    jax_out = jax_module(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
        rng_key=jax.random.key(12),
    )

    np.testing.assert_allclose(np.asarray(jax_out), _to_numpy(torch_out), atol=1e-5, rtol=1e-5)


@pytest.mark.consistency
def test_unet_parameterization_consistency():
    torch.manual_seed(1)
    inputs = _make_core_inputs()
    torch_generators, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)

    torch_unet = TorchUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True)
    torch_unet.eval()
    torch_module = torch_parameterizations.UNetParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        unet=torch_unet,
        spec_shape=SPEC_SHAPE,
    )
    torch_module.eval()

    jax_unet = JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(1))
    jax_module = JaxUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=jax_unet,
        spec_shape=SPEC_SHAPE,
        use_running_average=True,
    )
    convert_torch_parameterization_to_jax(torch_module, jax_module)

    with torch.no_grad():
        torch_out = torch_module(
            inputs["torch_spectra"],
            inputs["torch_environ"],
            inputs["torch_metadata"],
            inputs["torch_mask"],
        )

    jax_out = jax_module(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
    )

    np.testing.assert_allclose(np.asarray(jax_out), _to_numpy(torch_out), atol=1e-4, rtol=1e-4)


@pytest.mark.consistency
def test_sampling_unet_parameterization_consistency_when_sampling_all_points():
    torch.manual_seed(2)
    inputs = _make_core_inputs()
    torch_generators, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)

    torch_unet = TorchUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True)
    torch_unet.eval()
    torch_module = torch_parameterizations.SamplingUNetParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        unet=torch_unet,
        spec_shape=SPEC_SHAPE,
        sample_ratio=1.0,
        min_samples=1,
        num_intra_batch_block=3,
    )
    torch_module.eval()

    jax_unet = JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(2))
    jax_module = JaxSamplingUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=jax_unet,
        spec_shape=SPEC_SHAPE,
        use_running_average=True,
        sample_ratio=1.0,
        min_samples=1,
        num_intra_batch_block=3,
    )
    convert_torch_parameterization_to_jax(torch_module, jax_module)

    with torch.no_grad():
        torch_out = torch_module(
            inputs["torch_spectra"],
            inputs["torch_environ"],
            inputs["torch_metadata"],
            inputs["torch_mask"],
        )

    jax_out = jax_module(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
        rng_key=jax.random.key(11),
    )

    np.testing.assert_allclose(np.asarray(jax_out), _to_numpy(torch_out), atol=1e-4, rtol=1e-4)


@pytest.mark.consistency
def test_compute_input_norm_consistency():
    torch.manual_seed(3)
    torch_loader = _make_torch_loader()
    jax_loader = [
        tuple(_to_numpy(item) for item in batch)
        for batch in torch_loader
    ]

    stub_metadata = _make_stub_metadata()
    torch_model = _TorchModelStub(
        metadata={
            key: torch.tensor(value) if isinstance(value, np.ndarray) else value
            for key, value in stub_metadata.items()
        }
    )
    jax_model = _JaxModelStub(metadata=stub_metadata)

    torch_generators, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)
    torch_module = torch_parameterizations.UNetParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        unet=TorchUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True),
        spec_shape=SPEC_SHAPE,
        norm_feature=["wind", "sdn"],
        norm_mode="minmax",
    )
    jax_module = JaxUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(3)),
        spec_shape=SPEC_SHAPE,
        norm_feature=["wind", "sdn"],
        norm_mode="minmax",
        use_running_average=True,
    )

    torch_min, torch_scale, torch_mode, torch_features = torch_module.compute_input_norm(torch_loader, torch_model, "cpu")
    jax_min, jax_scale, jax_mode, jax_features = jax_module.compute_input_norm(jax_loader, jax_model)

    assert jax_mode == torch_mode
    assert list(jax_features) == list(torch_features)
    np.testing.assert_allclose(np.asarray(jax_min), _to_numpy(torch_min), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(jax_scale), _to_numpy(torch_scale), atol=1e-6, rtol=1e-6)


@pytest.mark.consistency
def test_sampling_mask_is_deterministic_for_same_rng_seed():
    _, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)
    module = JaxSamplingUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(4)),
        spec_shape=SPEC_SHAPE,
        use_running_average=True,
        sample_ratio=0.5,
        min_samples=1,
        num_intra_batch_block=2,
    )

    mask = jnp.asarray(
        [[[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 0]]],
        dtype=jnp.float32,
    )
    first = module.build_sample_mask(mask, jax.random.key(9), (1, 3, 4))
    second = module.build_sample_mask(mask, jax.random.key(9), (1, 3, 4))
    third = module.build_sample_mask(mask, jax.random.key(10), (1, 3, 4))

    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    assert int(np.asarray(first).sum()) == 4
    assert not np.array_equal(np.asarray(first), np.asarray(third))


@pytest.mark.consistency
def test_sampling_mlp_mask_is_deterministic_for_same_rng_seed():
    _, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)
    module = JaxSamplingMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
        sample_ratio=0.5,
        min_samples=1,
        num_intra_batch_block=2,
        rngs=nnx.Rngs(5),
    )

    mask = jnp.asarray(
        [[[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 0]]],
        dtype=jnp.float32,
    )
    first = module.build_sample_mask(mask, jax.random.key(9), (1, 3, 4))
    second = module.build_sample_mask(mask, jax.random.key(9), (1, 3, 4))
    third = module.build_sample_mask(mask, jax.random.key(10), (1, 3, 4))

    np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    assert int(np.asarray(first).sum()) == 4
    assert not np.array_equal(np.asarray(first), np.asarray(third))


@pytest.mark.jit
def test_mlp_parameterization_jit_compilable():
    inputs = _make_core_inputs(batch_size=1, height=2, width=3)
    _, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)
    module = JaxMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
        rngs=nnx.Rngs(20),
    )

    jitted = nnx.jit(module)
    out = jitted(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
    )
    assert out.shape == inputs["jax_spectra"].shape


@pytest.mark.consistency
def test_mlp_parameterization_works_without_explicit_rngs():
    inputs = _make_core_inputs(batch_size=1, height=2, width=3)
    _, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)
    module = JaxMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
    )

    out = module(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
    )
    assert hasattr(module, "spectra_entransform")
    assert out.shape == inputs["jax_spectra"].shape


@pytest.mark.jit
def test_unet_parameterization_jit_compilable():
    inputs = _make_core_inputs(batch_size=1, height=2, width=3)
    _, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)
    module = JaxUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(21)),
        spec_shape=SPEC_SHAPE,
        use_running_average=True,
    )

    jitted = nnx.jit(module)
    out = jitted(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
    )
    assert out.shape == inputs["jax_spectra"].shape


@pytest.mark.jit
def test_sampling_unet_parameterization_jit_compilable():
    inputs = _make_core_inputs(batch_size=1, height=2, width=3)
    _, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)
    module = JaxSamplingUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(22)),
        spec_shape=SPEC_SHAPE,
        use_running_average=True,
        sample_ratio=0.5,
        min_samples=1,
        num_intra_batch_block=2,
    )

    jitted = nnx.jit(
        lambda spectra, environ, metadata, mask, rng_key: module(
            spectra,
            environ,
            metadata,
            mask,
            rng_key=rng_key,
        )
    )
    out = jitted(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
        jax.random.key(23),
    )
    assert out.shape == inputs["jax_spectra"].shape


@pytest.mark.jit
def test_sampling_mlp_parameterization_jit_compilable():
    inputs = _make_core_inputs(batch_size=1, height=2, width=3)
    _, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)
    module = JaxSamplingMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
        sample_ratio=0.5,
        min_samples=1,
        num_intra_batch_block=2,
        rngs=nnx.Rngs(24),
    )

    jitted = nnx.jit(
        lambda spectra, environ, metadata, mask, rng_key: module(
            spectra,
            environ,
            metadata,
            mask,
            rng_key=rng_key,
        )
    )
    out = jitted(
        inputs["jax_spectra"],
        inputs["jax_environ"],
        inputs["jax_metadata"],
        inputs["jax_mask"],
        jax.random.key(25),
    )
    assert out.shape == inputs["jax_spectra"].shape


@pytest.mark.slow
def test_mlp_parameterization_timing_comparison():
    torch.manual_seed(30)
    inputs = _make_core_inputs(batch_size=4, height=8, width=8)
    torch_generators, jax_generators = _make_feature_generators(MLP_FEATURE_NAMES)

    torch_module = torch_parameterizations.MLPParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        mlp_input_dim=2880,
    )
    torch_module.eval()

    jax_module = JaxMLPParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        mlp_input_dim=2880,
        rngs=nnx.Rngs(30),
    )
    convert_torch_parameterization_to_jax(torch_module, jax_module)

    jitted = nnx.jit(jax_module)
    timings = _benchmark_networks(
        torch_forward=lambda: torch_module(
            inputs["torch_spectra"],
            inputs["torch_environ"],
            inputs["torch_metadata"],
            inputs["torch_mask"],
        ),
        jax_eager_forward=lambda: jax_module(
            inputs["jax_spectra"],
            inputs["jax_environ"],
            inputs["jax_metadata"],
            inputs["jax_mask"],
        ),
        jax_jit_forward=lambda: jitted(
            inputs["jax_spectra"],
            inputs["jax_environ"],
            inputs["jax_metadata"],
            inputs["jax_mask"],
        ),
    )

    print("\nMLP parameterization timing comparison (seconds)")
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


@pytest.mark.slow
def test_unet_parameterization_timing_comparison():
    torch.manual_seed(31)
    inputs = _make_core_inputs(batch_size=4, height=8, width=8)
    torch_generators, jax_generators = _make_feature_generators(UNET_FEATURE_NAMES)

    torch_unet = TorchUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True)
    torch_unet.eval()
    torch_module = torch_parameterizations.UNetParameterization(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
        feature_generators=torch_generators,
        unet=torch_unet,
        spec_shape=SPEC_SHAPE,
    )
    torch_module.eval()

    jax_unet = JaxUNet(in_channels=4, out_channels=1, base_channels=8, depth=2, bilinear=True, rngs=nnx.Rngs(31))
    jax_module = JaxUNetParameterization(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
        feature_generators=jax_generators,
        unet=jax_unet,
        spec_shape=SPEC_SHAPE,
        use_running_average=True,
    )
    convert_torch_parameterization_to_jax(torch_module, jax_module)

    jitted = nnx.jit(jax_module)
    timings = _benchmark_networks(
        torch_forward=lambda: torch_module(
            inputs["torch_spectra"],
            inputs["torch_environ"],
            inputs["torch_metadata"],
            inputs["torch_mask"],
        ),
        jax_eager_forward=lambda: jax_module(
            inputs["jax_spectra"],
            inputs["jax_environ"],
            inputs["jax_metadata"],
            inputs["jax_mask"],
        ),
        jax_jit_forward=lambda: jitted(
            inputs["jax_spectra"],
            inputs["jax_environ"],
            inputs["jax_metadata"],
            inputs["jax_mask"],
        ),
    )

    print("\nUNet parameterization timing comparison (seconds)")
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