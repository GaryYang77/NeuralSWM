# -*- coding: utf-8 -*-
"""
Gate 0 Tests: Baseline reproducibility and infrastructure verification.

These tests verify that:
1. PyTorch baselines exist and are loadable
2. Baselines are reproducible (re-running produces identical results)
3. JAX environment is functional
4. Type aliases are correctly defined

Usage:
    pytest tests/test_gate0.py -v
"""

import os
import sys
import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

FIXTURES_DIR = os.path.join(PROJECT_ROOT, "tests", "fixtures")

STANDARD_CONFIGS = [
    "default_config",
    "model_unetParam_c5",
    "model_unetParam_c5_sampling",
    "model_mlpParam_c5_sdnEmb2_NNTend",
    "model_mlpParam_c5_sdnEmb2_NNTend_sampling",
]


# =============================================================================
# T0: Baseline existence and completeness
# =============================================================================

class TestBaselineExistence:
    """Verify all baseline files exist and contain required keys."""

    def test_shared_inputs_exist(self):
        path = os.path.join(FIXTURES_DIR, "shared_inputs.npz")
        assert os.path.exists(path), f"shared_inputs.npz not found at {path}"
        data = np.load(path)
        required_keys = ["spectra", "boundary_condition", "mask",
                         "wind_u", "wind_v", "depth", "lon", "lat", "theta", "freq"]
        for key in required_keys:
            assert key in data, f"Key '{key}' missing from shared_inputs.npz"

    @pytest.mark.parametrize("config_name", STANDARD_CONFIGS)
    def test_baseline_file_exists(self, config_name):
        path = os.path.join(FIXTURES_DIR, f"{config_name}_baseline.npz")
        assert os.path.exists(path), f"Baseline file not found: {path}"

    @pytest.mark.parametrize("config_name", STANDARD_CONFIGS)
    def test_baseline_contains_required_keys(self, config_name):
        path = os.path.join(FIXTURES_DIR, f"{config_name}_baseline.npz")
        data = np.load(path)
        required_keys = [
            "spectra_input", "output_spectra",
            "wavenum", "group_velocity", "stot",
            "mask", "depth", "lon", "lat", "theta", "freq",
        ]
        for key in required_keys:
            assert key in data, f"Key '{key}' missing from {config_name}_baseline.npz"

    @pytest.mark.parametrize("config_name", STANDARD_CONFIGS)
    def test_baseline_shapes_consistent(self, config_name):
        data = np.load(os.path.join(FIXTURES_DIR, f"{config_name}_baseline.npz"))
        spectra_shape = data["spectra_input"].shape
        output_shape = data["output_spectra"].shape
        assert spectra_shape == output_shape, (
            f"Input shape {spectra_shape} != output shape {output_shape}"
        )
        assert len(spectra_shape) == 5, f"Expected 5D spectra, got {len(spectra_shape)}D"
        # B, Nlon, Nlat, D, F
        assert spectra_shape[3] == 24, f"Expected D=24 directions, got {spectra_shape[3]}"
        assert spectra_shape[4] == 30, f"Expected F=30 frequencies, got {spectra_shape[4]}"


# =============================================================================
# T0: Baseline reproducibility (from Plan_and_Review.md)
# =============================================================================

@pytest.mark.consistency
class TestBaselineReproducibility:
    """Ensure PyTorch baseline is bitwise reproducible on re-run."""

    @pytest.mark.parametrize("config_name", STANDARD_CONFIGS)
    def test_baseline_reproducibility(self, config_name):
        """T0: Re-running baseline generation produces identical results."""
        import torch
        import gin
        from neuralwave import (
            architecture, encoders, decoders,
            parameterizations, transforms, mappers, embeddings
        )
        from waden_hpc import (
            integrator, tendencies, flux_calculation,
            physics_calculation, boundary_process
        )
        from networks import mlp_custom

        # Load saved baseline
        baseline = np.load(
            os.path.join(FIXTURES_DIR, f"{config_name}_baseline.npz")
        )

        # Set seeds identically
        torch.manual_seed(42)
        np.random.seed(42)

        device = torch.device("cpu")

        # Rebuild model
        gin.clear_config()
        gin.parse_config_file(
            os.path.join(PROJECT_ROOT, "standard_configs", f"{config_name}.gin")
        )
        model = architecture.ModelArchitecture().to(device)

        lon_t = torch.from_numpy(baseline["lon"]).to(device)
        lat_t = torch.from_numpy(baseline["lat"]).to(device)
        theta_t = torch.from_numpy(baseline["theta"]).to(device)
        freq_t = torch.from_numpy(baseline["freq"]).to(device)
        model.set_wave_environment(lon_t, lat_t, theta_t, freq_t)

        spectra = torch.from_numpy(baseline["spectra_input"]).to(device)
        boundary_condition = torch.from_numpy(baseline["boundary_condition"]).to(device)
        mask = torch.from_numpy(baseline["mask"]).to(device)
        depth = torch.from_numpy(baseline["depth"]).to(device)
        wind_u = torch.from_numpy(baseline["wind_u"]).to(device)
        wind_v = torch.from_numpy(baseline["wind_v"]).to(device)

        environments = {
            "depth": depth,
            "wind_u": wind_u,
            "wind_v": wind_v,
            "bathymetry": depth.unsqueeze(-1).unsqueeze(-1),
        }

        with torch.no_grad():
            output_2 = model(
                spectra=spectra,
                environments=environments,
                mask=mask,
                boundary_condition=boundary_condition,
            )

        np.testing.assert_array_equal(
            baseline["output_spectra"],
            output_2.detach().cpu().numpy(),
            err_msg=f"Reproducibility FAILED for {config_name}",
        )


# =============================================================================
# JAX environment verification
# =============================================================================

class TestJAXEnvironment:
    """Verify JAX environment is functional."""

    def test_jax_import(self):
        import jax
        import jax.numpy as jnp
        result = jnp.ones(3)
        np.testing.assert_array_equal(result, np.ones(3))

    def test_jax_jit(self):
        import jax
        import jax.numpy as jnp

        @jax.jit
        def add(a, b):
            return a + b

        result = add(jnp.ones(3), jnp.ones(3))
        np.testing.assert_array_equal(result, np.full(3, 2.0))

    def test_flax_nnx_import(self):
        from flax import nnx
        assert hasattr(nnx, "Module")
        assert hasattr(nnx, "Linear")

    def test_optax_import(self):
        import optax
        assert hasattr(optax, "adamw")

    def test_jaxtyping_import(self):
        from jaxtyping import Float, Array
        # Just verify import works
        assert Float is not None


# =============================================================================
# Type aliases verification
# =============================================================================

class TestTypeAliases:
    """Verify JAX type aliases are correctly defined and importable."""

    def test_physics_typing_imports(self):
        from physics_jax.typing import (
            FieldSpectra, StationSpectra, GroupVelocity,
            ValidMask, SeaMask, BoundaryCondition, StotSpectra,
            Lon, Lat, Theta, Freqs, Wavenumbers, Depth,
            EnvironmentDataDict, MetadataDict,
            FluxCalculator, BoundaryUpdater, TendencyCalculator,
        )

    def test_neuralwave_typing_imports(self):
        from neuralwave_jax.typing import (
            FieldSpectra, MLPInput, MLPOutput,
            UNetInput, UNetOutput, EmbeddingOutput, ConfigDict,
        )

    def test_neuralwave_reexports_physics_types(self):
        """neuralwave_jax.typing should re-export all physics types."""
        from neuralwave_jax.typing import (
            FieldSpectra, ValidMask, MetadataDict,
            FluxCalculator, BoundaryUpdater,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
