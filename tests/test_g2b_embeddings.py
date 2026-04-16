# -*- coding: utf-8 -*-
"""G2B embedding consistency tests: JAX pure functions vs PyTorch modules."""

import os
import sys

import jax
import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuralwave import embeddings as torch_embeddings
from neuralwave_jax import embeddings as jax_embeddings


EMBEDDING_NAMES = [
    "ConstEmbeddings",
    "BaseWindEmbeddings",
    "BaseBathyEmbeddings",
    "WindEmbeddings",
    "NewWindEmbeddings",
    "SdnEmbeddings",
    "SdnEmbeddings2",
    "WwInterEmbeddings",
    "NeighborLandEmbeddings",
    "WindEmbeddings_Vec",
    "SdnEmbeddings_Vec",
    "WindEmbeddings_Vec2",
    "SdnEmbeddings_Vec2",
    "WindEmbeddings_noCg",
    "SdnEmbeddings_OnlyDepth",
    "WindEmbeddings_noCg_Square",
]

EMBEDDING_ATOL = {
    "NewWindEmbeddings": 2e-5,
}


def _make_inputs(batch_size=2, height=4, width=5, spec_shape=(24, 30)):
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.0, 500.0, size=(batch_size, height, width)).astype(np.float32)
    depth[0, 0, 0] = 0.0
    if batch_size > 1:
        depth[1, -1, -1] = 0.0

    theta = np.linspace(0.0, 2.0 * np.pi, spec_shape[0], endpoint=False, dtype=np.float32).reshape(1, 1, 1, spec_shape[0], 1)
    freq = np.linspace(0.05, 0.5, spec_shape[1], dtype=np.float32).reshape(1, 1, 1, 1, spec_shape[1])
    dfreq = np.linspace(0.01, 0.03, spec_shape[1], dtype=np.float32)
    wavenum = rng.uniform(0.02, 3.0, size=(batch_size, height, width, 1, spec_shape[1])).astype(np.float32)
    cg = rng.uniform(0.5, 15.0, size=(batch_size, height, width, spec_shape[0], spec_shape[1])).astype(np.float32)

    spectra_points = rng.uniform(
        0.0,
        1.0,
        size=(batch_size * height * width, 1, spec_shape[0], spec_shape[1]),
    ).astype(np.float32)

    environ_np = {
        "wind_u": rng.normal(0.0, 5.0, size=(batch_size, height, width)).astype(np.float32),
        "wind_v": rng.normal(0.0, 5.0, size=(batch_size, height, width)).astype(np.float32),
        "depth": depth,
        "bathymetry": depth[..., None, None],
    }
    metadata_np = {
        "theta": theta,
        "freq": freq,
        "DFreq": dfreq,
        "Dlon": np.float32(0.25),
        "Dlat": np.float32(0.5),
        "wavenum": wavenum,
        "Cg": cg,
    }

    torch_environ = {key: torch.tensor(value) for key, value in environ_np.items()}
    torch_metadata = {key: torch.tensor(value) if isinstance(value, np.ndarray) else value for key, value in metadata_np.items()}

    jax_environ = {key: value for key, value in environ_np.items()}
    jax_metadata = {key: value for key, value in metadata_np.items()}

    return (
        torch.tensor(spectra_points),
        spectra_points,
        torch_environ,
        jax_environ,
        torch_metadata,
        jax_metadata,
        batch_size * height * width,
    )


@pytest.mark.consistency
@pytest.mark.parametrize("embedding_name", EMBEDDING_NAMES)
def test_embedding_consistency(embedding_name):
    (
        torch_spectra_points,
        jax_spectra_points,
        torch_environ,
        jax_environ,
        torch_metadata,
        jax_metadata,
        num_spatial_points,
    ) = _make_inputs()

    torch_generator = getattr(torch_embeddings, embedding_name)()
    jax_generator = jax_embeddings.create_feature_generator(embedding_name)
    if embedding_name == "BaseBathyEmbeddings":
        torch_environ = dict(torch_environ)
        jax_environ = dict(jax_environ)
        torch_environ["bathymetry"] = torch_environ["depth"]
        jax_environ["bathymetry"] = jax_environ["depth"]

    with torch.no_grad():
        torch_out = torch_generator(
            torch_spectra_points,
            torch_environ,
            torch_metadata,
            num_spatial_points,
        ).detach().cpu().numpy()

    jax_out = np.asarray(
        jax_generator(
            jax_spectra_points,
            jax_environ,
            jax_metadata,
            num_spatial_points,
        )
    )

    atol = EMBEDDING_ATOL.get(embedding_name, 1e-4)
    np.testing.assert_allclose(jax_out, torch_out, atol=atol, rtol=1e-3)


@pytest.mark.consistency
def test_embedding_registry_covers_expected_generators():
    assert tuple(EMBEDDING_NAMES) == tuple(name for name in jax_embeddings.FEATURE_GENERATOR_NAMES if name != "NeighborLandEmbeddings2")


@pytest.mark.consistency
@pytest.mark.parametrize(
    "embedding_name",
    [
        "ConstEmbeddings",
        "WindEmbeddings",
        "SdnEmbeddings2",
        "NeighborLandEmbeddings",
        "WwInterEmbeddings"
    ],
)
def test_embedding_factory_returns_callable(embedding_name):
    generator = jax_embeddings.create_feature_generator(embedding_name)
    assert callable(generator)


@pytest.mark.jit
@pytest.mark.parametrize(
    "embedding_name",
    [
        "ConstEmbeddings",
        "WindEmbeddings",
        "SdnEmbeddings2",
        "NeighborLandEmbeddings",
        "WindEmbeddings_Vec2",
        "WwInterEmbeddings"
    ],
)
def test_embedding_jit_compilable(embedding_name):
    _, jax_spectra_points, _, jax_environ, _, jax_metadata, _ = _make_inputs(batch_size=1, height=3, width=4)
    generator = jax_embeddings.create_feature_generator(embedding_name)
    jitted = jax.jit(generator)
    out = jitted(jax_spectra_points, jax_environ, jax_metadata)
    assert np.asarray(out).shape[0] == jax_spectra_points.shape[0]