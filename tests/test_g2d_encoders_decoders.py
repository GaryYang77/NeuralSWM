# -*- coding: utf-8 -*-
"""G2D encoder/decoder/transform consistency tests: JAX vs PyTorch."""

import os
import sys

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuralwave import decoders as torch_decoders
from neuralwave import encoders as torch_encoders
from neuralwave import mappers as torch_mappers
from neuralwave import transforms as torch_transforms
from neuralwave_jax.decoders import BaseDecoder as JaxBaseDecoder
from neuralwave_jax.encoders import BaseEncoder as JaxBaseEncoder
from neuralwave_jax.mappers import BaseSpatialMapper as JaxBaseSpatialMapper
from neuralwave_jax.mappers import BaseSpecMapper as JaxBaseSpecMapper
from neuralwave_jax.transforms import BaseDeTransform as JaxBaseDeTransform
from neuralwave_jax.transforms import BaseEnTransform as JaxBaseEnTransform
from neuralwave_jax.transforms import NoDeTransform as JaxNoDeTransform
from neuralwave_jax.transforms import NoEnTransform as JaxNoEnTransform


def _make_inputs(batch_size=2, height=4, width=5, depth=24, freq=30):
    rng = np.random.default_rng(123)
    spectra = rng.normal(size=(batch_size, height, width, depth, freq)).astype(np.float32)
    mask = rng.integers(0, 2, size=(batch_size, height, width), dtype=np.int32).astype(np.float32)
    mask[:, 0, 0] = 1.0
    environ = {
        "depth": rng.uniform(1.0, 100.0, size=(batch_size, height, width)).astype(np.float32),
        "wind_u": rng.normal(size=(batch_size, height, width)).astype(np.float32),
        "wind_v": rng.normal(size=(batch_size, height, width)).astype(np.float32),
    }
    return {
        "torch_spectra": torch.tensor(spectra),
        "jax_spectra": jnp.asarray(spectra),
        "torch_mask": torch.tensor(mask),
        "jax_mask": jnp.asarray(mask),
        "torch_environ": {key: torch.tensor(value) for key, value in environ.items()},
        "jax_environ": environ,
    }


@pytest.mark.consistency
@pytest.mark.parametrize(
    ("torch_transform", "jax_transform"),
    [
        (torch_transforms.NoEnTransform(), JaxNoEnTransform()),
        (torch_transforms.BaseEnTransform(), JaxBaseEnTransform()),
    ],
)
def test_encoder_transform_consistency(torch_transform, jax_transform):
    inputs = _make_inputs()
    torch_out = torch_transform(inputs["torch_spectra"], inputs["torch_mask"])
    jax_out = jax_transform(inputs["jax_spectra"], inputs["jax_mask"])
    np.testing.assert_allclose(np.asarray(jax_out), torch_out.detach().cpu().numpy(), atol=1e-6, rtol=1e-6)


@pytest.mark.consistency
@pytest.mark.parametrize(
    ("torch_transform", "jax_transform"),
    [
        (torch_transforms.NoDeTransform(), JaxNoDeTransform()),
        (torch_transforms.BaseDeTransform(), JaxBaseDeTransform()),
    ],
)
def test_decoder_transform_consistency(torch_transform, jax_transform):
    inputs = _make_inputs()
    if isinstance(torch_transform, torch_transforms.NoDeTransform):
        torch_input = torch_transforms.NoEnTransform()(inputs["torch_spectra"], inputs["torch_mask"])
        jax_input = JaxNoEnTransform()(inputs["jax_spectra"], inputs["jax_mask"])
    else:
        torch_input = inputs["torch_spectra"]
        jax_input = inputs["jax_spectra"]

    torch_out = torch_transform(torch_input, inputs["torch_mask"])
    jax_out = jax_transform(jax_input, inputs["jax_mask"])
    np.testing.assert_allclose(np.asarray(jax_out), torch_out.detach().cpu().numpy(), atol=1e-6, rtol=1e-6)


@pytest.mark.consistency
def test_base_encoder_consistency():
    inputs = _make_inputs()
    torch_module = torch_encoders.BaseEncoder(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
    )
    jax_module = JaxBaseEncoder(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
    )

    with torch.no_grad():
        torch_out = torch_module(inputs["torch_spectra"], inputs["torch_environ"], inputs["torch_mask"])
    jax_out = jax_module(inputs["jax_spectra"], inputs["jax_environ"], inputs["jax_mask"])

    np.testing.assert_allclose(np.asarray(jax_out), torch_out.detach().cpu().numpy(), atol=1e-6, rtol=1e-6)


@pytest.mark.consistency
def test_base_decoder_consistency():
    inputs = _make_inputs()
    torch_module = torch_decoders.BaseDecoder(
        spectra_entransform=torch_transforms.BaseEnTransform(),
        spectra_detransform=torch_transforms.BaseDeTransform(),
        spectra_mapper=torch_mappers.BaseSpecMapper(),
        spatial_mapper=torch_mappers.BaseSpatialMapper(),
    )
    jax_module = JaxBaseDecoder(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
    )

    with torch.no_grad():
        torch_out = torch_module(inputs["torch_spectra"], inputs["torch_environ"], inputs["torch_mask"])
    jax_out = jax_module(inputs["jax_spectra"], inputs["jax_environ"], inputs["jax_mask"])

    np.testing.assert_allclose(np.asarray(jax_out), torch_out.detach().cpu().numpy(), atol=1e-6, rtol=1e-6)


@pytest.mark.jit
def test_base_encoder_jit_compilable():
    inputs = _make_inputs(batch_size=1, height=2, width=3, depth=4, freq=5)
    model = JaxBaseEncoder(
        spectra_entransform=JaxBaseEnTransform(),
        spectra_detransform=JaxBaseDeTransform(),
        spectra_mapper=JaxBaseSpecMapper(),
        spatial_mapper=JaxBaseSpatialMapper(),
    )

    jitted = nnx.jit(model)
    out = jitted(inputs["jax_spectra"], inputs["jax_environ"], inputs["jax_mask"])
    assert out.shape == inputs["jax_spectra"].shape