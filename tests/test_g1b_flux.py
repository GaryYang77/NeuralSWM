# -*- coding: utf-8 -*-
"""G1B flux consistency tests: JAX vs PyTorch."""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from physics_jax.flux import (
    get_stencils,
    quickest_flux,
    theta_flux,
    wavenumber_flux,
)
from waden_hpc.flux_calculation import QuickestFlux as TorchQuickestFlux
from waden_hpc.flux_calculation import ThetaFlux as TorchThetaFlux
from waden_hpc.flux_calculation import WavenumberFlux as TorchWavenumberFlux


def _to_torch(array):
    return torch.tensor(np.asarray(array), dtype=torch.float32)


@pytest.fixture(scope="module")
def flux_inputs():
    rng = np.random.default_rng(42)

    spectra = rng.uniform(0.0, 2.0, size=(2, 6, 5, 8, 7)).astype(np.float32)
    cg = rng.uniform(-1.5, 1.5, size=(2, 6, 5, 8, 7)).astype(np.float32)
    land_mask = (rng.uniform(size=(2, 6, 5, 1, 1)) > 0.25).astype(np.float32)

    dgrid_xy = rng.uniform(0.5, 2.5, size=(2, 6, 5, 1, 1)).astype(np.float32)
    dgrid_theta = rng.uniform(0.2, 1.2, size=(1, 1, 1, 8, 1)).astype(np.float32)

    wavenum_base = np.linspace(0.05, 1.25, 7, dtype=np.float32)
    wavenum = np.broadcast_to(wavenum_base.reshape(1, 1, 1, 1, 7), spectra.shape).copy()

    return {
        "spectra": spectra,
        "cg": cg,
        "land_mask": land_mask,
        "dgrid_xy": dgrid_xy,
        "dgrid_theta": dgrid_theta,
        "wavenum": wavenum,
        "dt": 3600.0,
        "khf": 0.8,
        "khf_index": int(np.max(np.where(wavenum_base >= 0.8)[0])),
    }


class TestQuickestFluxConsistency:
    @pytest.mark.consistency
    def test_quickest_flux_x_consistency(self, flux_inputs):
        spectra = flux_inputs["spectra"]
        cg = flux_inputs["cg"]
        land_mask = flux_inputs["land_mask"]
        dgrid = flux_inputs["dgrid_xy"]
        dt = flux_inputs["dt"]

        torch_flux = TorchQuickestFlux()
        torch_minus, torch_plus = torch_flux.calculate_flux(
            N=_to_torch(spectra),
            Cg=_to_torch(cg),
            Dgrid=_to_torch(dgrid),
            target_dim=1,
            land_mask=_to_torch(land_mask).bool(),
            dt=dt,
        )
        print("Torch FLN_minus:", torch_minus.mean())
        print("Torch FLN_plus:", torch_plus.mean())

        jax_minus, jax_plus = quickest_flux(
            N=jnp.array(spectra),
            Cg=jnp.array(cg),
            Dgrid=jnp.array(dgrid),
            target_dim=1,
            land_mask=jnp.array(land_mask),
            dt=dt,
        )
        print("JAX FLN_minus:", jax_minus.mean())
        print("JAX FLN_plus:", jax_plus.mean())
        
        np.testing.assert_allclose(np.asarray(jax_minus), torch_minus.numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(jax_plus), torch_plus.numpy(), atol=1e-6, rtol=1e-5)

    @pytest.mark.consistency
    @pytest.mark.parametrize("target_dim", [1, 2])
    def test_quickest_flux_spatial_dims(self, flux_inputs, target_dim):
        torch_flux = TorchQuickestFlux()
        dgrid = flux_inputs["dgrid_xy"]

        torch_minus, torch_plus = torch_flux.calculate_flux(
            N=_to_torch(flux_inputs["spectra"]),
            Cg=_to_torch(flux_inputs["cg"]),
            Dgrid=_to_torch(dgrid),
            target_dim=target_dim,
            land_mask=_to_torch(flux_inputs["land_mask"]).bool(),
            dt=flux_inputs["dt"],
        )
        jax_minus, jax_plus = quickest_flux(
            N=jnp.array(flux_inputs["spectra"]),
            Cg=jnp.array(flux_inputs["cg"]),
            Dgrid=jnp.array(dgrid),
            target_dim=target_dim,
            land_mask=jnp.array(flux_inputs["land_mask"]),
            dt=flux_inputs["dt"],
        )

        np.testing.assert_allclose(np.asarray(jax_minus), torch_minus.numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(jax_plus), torch_plus.numpy(), atol=1e-6, rtol=1e-5)

    @pytest.mark.consistency
    def test_theta_flux_consistency(self, flux_inputs):
        torch_flux = TorchThetaFlux()
        torch_minus, torch_plus = torch_flux.calculate_flux(
            N=_to_torch(flux_inputs["spectra"]),
            Cg=_to_torch(flux_inputs["cg"]),
            Dgrid=_to_torch(flux_inputs["dgrid_theta"]),
            target_dim=3,
            land_mask=None,
            dt=flux_inputs["dt"],
        )
        jax_minus, jax_plus = theta_flux(
            N=jnp.array(flux_inputs["spectra"]),
            Cg=jnp.array(flux_inputs["cg"]),
            Dgrid=jnp.array(flux_inputs["dgrid_theta"]),
            target_dim=3,
            land_mask=None,
            dt=flux_inputs["dt"],
        )

        np.testing.assert_allclose(np.asarray(jax_minus), torch_minus.numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(jax_plus), torch_plus.numpy(), atol=1e-6, rtol=1e-5)

    @pytest.mark.consistency
    def test_wavenumber_flux_consistency(self, flux_inputs):
        torch_flux = TorchWavenumberFlux()
        stable_khf = 999.0
        torch_minus, torch_plus = torch_flux.calculate_flux(
            N=_to_torch(flux_inputs["spectra"]),
            Cg=_to_torch(flux_inputs["cg"]),
            wavenum=_to_torch(flux_inputs["wavenum"]),
            target_dim=4,
            land_mask=None,
            dt=flux_inputs["dt"],
            khf=stable_khf,
            m=5.0,
        )
        jax_minus, jax_plus = wavenumber_flux(
            N=jnp.array(flux_inputs["spectra"]),
            Cg=jnp.array(flux_inputs["cg"]),
            wavenum=jnp.array(flux_inputs["wavenum"]),
            target_dim=4,
            land_mask=None,
            dt=flux_inputs["dt"],
            khf=stable_khf,
            m=5.0,
            khf_index=None,
        )

        np.testing.assert_allclose(np.asarray(jax_minus), torch_minus.numpy(), atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(jax_plus), torch_plus.numpy(), atol=1e-6, rtol=1e-5)


class TestFluxBehavior:
    @pytest.mark.consistency
    def test_tvd_limiter_preserves_monotonicity(self):
        spectra = np.linspace(0.0, 1.0, 5, dtype=np.float32).reshape(1, 1, 5, 1, 1)
        spectra = np.broadcast_to(spectra, (1, 4, 5, 3, 2)).copy()
        cg = np.ones_like(spectra, dtype=np.float32) * 0.1
        dgrid = np.ones((1, 4, 5, 1, 1), dtype=np.float32)

        jax_minus, _ = quickest_flux(
            N=jnp.array(spectra),
            Cg=jnp.array(cg),
            Dgrid=jnp.array(dgrid),
            target_dim=2,
            dt=0.5,
        )

        cg_im1, cg_i = get_stencils(jnp.array(cg), 2, pad_left=1, pad_right=0, mode="replicate")
        cg_b = 0.5 * (cg_im1 + cg_i)
        nb = np.asarray(jax_minus / cg_b)

        n_im2, _, n_i, _ = get_stencils(jnp.array(spectra), 2, pad_left=2, pad_right=1, mode="replicate")
        lower = np.minimum(np.asarray(n_im2), np.asarray(n_i))
        upper = np.maximum(np.asarray(n_im2), np.asarray(n_i))
        assert np.all(nb >= lower - 1e-6)
        assert np.all(nb <= upper + 1e-6)

    @pytest.mark.consistency
    def test_padding_behavior_matches_pytorch(self):
        tensor = np.arange(2 * 3 * 4 * 2 * 2, dtype=np.float32).reshape(2, 3, 4, 2, 2)

        jax_circular = get_stencils(jnp.array(tensor), 1, pad_left=2, pad_right=1, mode="circular")
        jax_replicate = get_stencils(jnp.array(tensor), 2, pad_left=2, pad_right=1, mode="replicate")

        torch_circular = TorchQuickestFlux()._apply_tvd_limiter
        del torch_circular
        from waden_hpc.flux_calculation import get_stencils as torch_get_stencils

        torch_circular_out = torch_get_stencils(_to_torch(tensor), 1, pad_left=2, pad_right=1, mode="circular")
        torch_replicate_out = torch_get_stencils(_to_torch(tensor), 2, pad_left=2, pad_right=1, mode="replicate")

        for jax_view, torch_view in zip(jax_circular, torch_circular_out):
            np.testing.assert_array_equal(np.asarray(jax_view), torch_view.numpy())
        for jax_view, torch_view in zip(jax_replicate, torch_replicate_out):
            np.testing.assert_array_equal(np.asarray(jax_view), torch_view.numpy())

    @pytest.mark.consistency
    def test_wavenumber_low_boundary_zero(self, flux_inputs):
        jax_minus, jax_plus = wavenumber_flux(
            N=jnp.array(flux_inputs["spectra"]),
            Cg=jnp.array(flux_inputs["cg"]),
            wavenum=jnp.array(flux_inputs["wavenum"]),
            target_dim=4,
            dt=flux_inputs["dt"],
            khf=None,
        )

        np.testing.assert_allclose(np.asarray(jax_minus[..., 0]), 0.0, atol=1e-7)
        assert jax_plus.shape == jax_minus.shape


class TestFluxJit:
    @pytest.mark.jit
    def test_quickest_flux_jit(self, flux_inputs):
        fn = jax.jit(quickest_flux, static_argnames=["target_dim", "dt", "eps"])
        minus, plus = fn(
            N=jnp.array(flux_inputs["spectra"]),
            Cg=jnp.array(flux_inputs["cg"]),
            Dgrid=jnp.array(flux_inputs["dgrid_xy"]),
            target_dim=1,
            land_mask=jnp.array(flux_inputs["land_mask"]),
            dt=flux_inputs["dt"],
        )
        assert minus.shape == plus.shape == flux_inputs["spectra"].shape

    @pytest.mark.jit
    def test_wavenumber_flux_jit(self, flux_inputs):
        fn = jax.jit(
            wavenumber_flux,
            static_argnames=["target_dim", "dt", "khf", "m", "khf_index", "eps"],
        )
        minus, plus = fn(
            N=jnp.array(flux_inputs["spectra"]),
            Cg=jnp.array(flux_inputs["cg"]),
            wavenum=jnp.array(flux_inputs["wavenum"]),
            target_dim=4,
            dt=flux_inputs["dt"],
            khf=flux_inputs["khf"],
            m=5.0,
            khf_index=flux_inputs["khf_index"],
        )
        assert minus.shape == plus.shape == flux_inputs["spectra"].shape