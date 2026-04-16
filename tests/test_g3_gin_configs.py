# -*- coding: utf-8 -*-
"""Gate 3 gin assembly smoke tests for JAX standard configs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuralwave_jax.architecture import create_jax_model_from_gin


FIXTURES_DIR = Path(PROJECT_ROOT) / "tests" / "fixtures"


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
def test_gin_configs_can_assemble_all_components(config_name):
    baseline = np.load(FIXTURES_DIR / f"{config_name}_baseline.npz")
    model = create_jax_model_from_gin(config_name)
    model.set_wave_environment(
        baseline["lon"].astype(np.float32),
        baseline["lat"].astype(np.float32),
        baseline["theta"].astype(np.float32),
        baseline["freq"].astype(np.float32),
    )

    environments = {
        "depth": baseline["depth"].astype(np.float32),
        "bathymetry": baseline["depth"].astype(np.float32)[..., None, None],
        "wind_u": baseline["wind_u"].astype(np.float32),
        "wind_v": baseline["wind_v"].astype(np.float32),
    }
    output = model(
        jnp.asarray(baseline["spectra_input"], dtype=jnp.float32),
        environments,
        jnp.asarray(baseline["mask"], dtype=bool),
        jnp.asarray(baseline["boundary_condition"], dtype=jnp.float32),
    )
    assert output.shape == baseline["output_spectra"].shape