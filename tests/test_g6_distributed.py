# -*- coding: utf-8 -*-
"""Gate 6 distributed infrastructure and consistency tests.

These tests require ≥ 4 JAX devices.  When running standalone, set::

    XLA_FLAGS='--xla_force_host_platform_device_count=4' pytest tests/test_g6_distributed.py

When running as part of the full suite, ``XLA_FLAGS`` must be set in the
shell **before** pytest starts, otherwise JAX will have already initialised
with a single device and these tests are automatically skipped.
"""

from __future__ import annotations

import os
import sys

# Try to configure 4 CPU devices.  This only works if JAX has not yet
# initialised its backend (i.e. when this file is run standalone).
if "jax" not in sys.modules:
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
    )

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
from flax import nnx
from jax.sharding import Mesh, NamedSharding, PartitionSpec

# Skip the entire module if we don't have enough devices.
pytestmark = pytest.mark.skipif(
    jax.device_count() < 4,
    reason=(
        f"Need ≥ 4 devices but only {jax.device_count()} available. "
        "Run standalone with XLA_FLAGS='--xla_force_host_platform_device_count=4'"
    ),
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from utils.distributed import (
    apply_spatial_transform,
    build_step_shardings,
    create_device_mesh,
    default_axis_names,
    gather_to_host,
    get_data_parallel_shardings,
    get_shardings,
    get_spatial_shardings,
    parse_mesh_shape,
    replicate_model,
    replicate_state,
    resolve_odd_grid_strategy,
    setup_distributed,
    shard_batch,
    spatial_plan_kind,
    spatial_plan_original_shape,
    transform_model_spatial_metadata,
    transform_spatial_array,
    transform_spatial_coordinates,
)
from inference.jax_core import compute_wave_parameters_jax
from inference import place_step_data

CONFIG_NAME = "model_mlpParam_c5_sdnEmb2_NNTend"
GRID_SHAPE = (4, 3)
SPEC_SHAPE = (24, 30)


def _wave_environment():
    lon = np.linspace(0, 3, GRID_SHAPE[0], dtype=np.float32)
    lat = np.linspace(-1, 1, GRID_SHAPE[1], dtype=np.float32)
    theta = np.linspace(0.0, 2 * np.pi, SPEC_SHAPE[0], endpoint=False, dtype=np.float32)
    freq = np.geomspace(0.05, 0.5, SPEC_SHAPE[1]).astype(np.float32)
    return lon, lat, theta, freq


def _random_batch(batch_size: int = 4, lead_time: int = 1, rng=None):
    """Create a synthetic 6-element training batch.

    Uses lead_time=1 by default to match the existing ``compute_loss``
    mask-broadcasting convention.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    B, T, Nlon, Nlat, D, F = batch_size, lead_time, *GRID_SHAPE, *SPEC_SHAPE
    spec_ini = rng.random((B, 1, Nlon, Nlat, D, F), dtype=np.float32)
    forcings = rng.random((B, T, Nlon, Nlat, 3), dtype=np.float32)
    bathy = rng.random((B, T, Nlon, Nlat, 1), dtype=np.float32)
    targets = rng.random((B, T, Nlon, Nlat, D, F), dtype=np.float32)
    mask = np.ones((B, 1, Nlon, Nlat, 1), dtype=np.float32)
    sparse = np.ones((B, 1, Nlon, Nlat, 1), dtype=np.float32)
    return (spec_ini, forcings, bathy, targets, mask, sparse)


# ==========================================================================
# Mesh creation tests
# ==========================================================================


class TestMeshCreation:
    """Tests for create_device_mesh and parse_mesh_shape."""

    def test_parse_mesh_shape_single(self):
        assert parse_mesh_shape("4") == (4,)

    def test_parse_mesh_shape_multi(self):
        assert parse_mesh_shape("2,2") == (2, 2)

    def test_parse_mesh_shape_3d(self):
        assert parse_mesh_shape("2,1,2") == (2, 1, 2)

    def test_default_axis_names_1d(self):
        assert default_axis_names((4,)) == ("data",)

    def test_default_axis_names_2d(self):
        assert default_axis_names((2, 2)) == ("data", "spatial")

    def test_default_axis_names_3d(self):
        assert default_axis_names((2, 1, 2)) == ("data", "lon", "lat")

    def test_create_1d_mesh(self):
        mesh = create_device_mesh((4,), ("data",))
        assert mesh.shape == {"data": 4}
        assert len(mesh.devices.flat) == 4

    def test_create_2d_mesh(self):
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        assert mesh.shape == {"data": 2, "spatial": 2}

    def test_mesh_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="requires 8 devices"):
            create_device_mesh((8,), ("data",))

    def test_axis_names_mismatch_raises(self):
        with pytest.raises(ValueError, match="axis_names has"):
            create_device_mesh((4,), ("data", "extra"))


# ==========================================================================
# Sharding spec tests
# ==========================================================================


class TestShardingSpecs:
    """Tests for get_data_parallel_shardings and get_spatial_shardings."""

    def test_data_parallel_batch_len(self):
        mesh = create_device_mesh((4,), ("data",))
        shardings = get_data_parallel_shardings(mesh)
        assert len(shardings["batch"]) == 6

    def test_data_parallel_batch_specs(self):
        mesh = create_device_mesh((4,), ("data",))
        shardings = get_data_parallel_shardings(mesh)
        for sh in shardings["batch"]:
            assert sh.spec[0] == "data"
            assert all(s is None for s in sh.spec[1:])

    def test_spatial_2d_spectra_spec(self):
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        shardings = get_spatial_shardings(mesh)
        spec_ini_sh = shardings["batch"][0]  # spec_ini is 6D
        assert spec_ini_sh.spec == PartitionSpec("data", None, "spatial", None, None, None)

    def test_spatial_2d_forcing_spec(self):
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        shardings = get_spatial_shardings(mesh)
        forcing_sh = shardings["batch"][1]
        assert forcing_sh.spec == PartitionSpec("data", None, "spatial", None, None)

    def test_get_shardings_auto_1d(self):
        mesh = create_device_mesh((4,), ("data",))
        shardings = get_shardings(mesh)
        assert shardings["batch"][0].spec[0] == "data"

    def test_get_shardings_auto_2d(self):
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        shardings = get_shardings(mesh)
        assert shardings["batch"][0].spec == PartitionSpec("data", None, "spatial", None, None, None)


class TestOddGridStrategy:
    """Tests for crop-first odd-grid distributed strategy helpers."""

    def test_resolve_crop_strategy_for_odd_grid(self):
        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        plan = resolve_odd_grid_strategy(GRID_SHAPE, mesh, "crop")
        assert spatial_plan_kind(plan) == "crop"
        assert plan.original_shape == GRID_SHAPE
        assert plan.cropped_shape == (4, 2)
        assert spatial_plan_original_shape(plan) is None

    def test_resolve_noop_when_grid_already_divisible(self):
        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        plan = resolve_odd_grid_strategy((4, 2), mesh, "crop")
        assert plan is None

    def test_resolve_pad_strategy_rejected(self):
        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        with pytest.raises(NotImplementedError, match="experimental and unstable"):
            resolve_odd_grid_strategy(GRID_SHAPE, mesh, "pad")

    def test_resolve_none_strategy_requires_divisible_grid(self):
        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        with pytest.raises(ValueError, match="odd-grid-strategy crop"):
            resolve_odd_grid_strategy(GRID_SHAPE, mesh, "none")

    def test_apply_crop_transform_to_batch(self):
        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        plan = resolve_odd_grid_strategy(GRID_SHAPE, mesh, "crop")
        batch = _random_batch(batch_size=2)
        cropped = apply_spatial_transform(batch, plan)

        assert cropped[0].shape == (2, 1, 4, 2, 24, 30)
        assert cropped[1].shape == (2, 1, 4, 2, 3)
        assert cropped[2].shape == (2, 1, 4, 2, 1)
        assert cropped[3].shape == (2, 1, 4, 2, 24, 30)
        assert cropped[4].shape == (2, 1, 4, 2, 1)
        assert cropped[5].shape == (2, 1, 4, 2, 1)

    def test_transform_spatial_coordinates_and_arrays(self):
        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        plan = resolve_odd_grid_strategy(GRID_SHAPE, mesh, "crop")
        lon = np.arange(GRID_SHAPE[0], dtype=np.float32)
        lat = np.arange(GRID_SHAPE[1], dtype=np.float32)
        lon_cropped, lat_cropped = transform_spatial_coordinates(lon, lat, plan)
        assert lon_cropped.shape == (4,)
        assert lat_cropped.shape == (2,)

        mask = np.ones((1, 1, GRID_SHAPE[0], GRID_SHAPE[1], 1), dtype=bool)
        mask_cropped = transform_spatial_array(mask, plan, (2, 3))
        assert mask_cropped.shape == (1, 1, 4, 2, 1)

    def test_transform_model_metadata_dispatcher(self):
        class DummyModel:
            pass

        mesh = create_device_mesh((1, 2, 2), ("data", "lon", "lat"))
        plan = resolve_odd_grid_strategy(GRID_SHAPE, mesh, "crop")
        model = DummyModel()
        model.metadata = {
            "grid": np.ones((1, GRID_SHAPE[0], GRID_SHAPE[1], 1), dtype=np.float32),
            "depth": np.ones((1, GRID_SHAPE[0], GRID_SHAPE[1], 1, 1), dtype=np.float32),
            "freq": np.ones((1, 1, 1, 1, SPEC_SHAPE[1]), dtype=np.float32),
        }

        transform_model_spatial_metadata(model, plan)

        assert model.metadata["grid"].shape == (1, 4, 2, 1)
        assert model.metadata["depth"].shape == (1, 4, 2, 1, 1)
        assert model.metadata["freq"].shape == (1, 1, 1, 1, SPEC_SHAPE[1])


# ==========================================================================
# Shard / gather roundtrip tests
# ==========================================================================


class TestShardGather:
    """Tests for shard_batch and gather_to_host."""

    def test_shard_batch_data_parallel(self):
        mesh = create_device_mesh((4,), ("data",))
        shardings = get_data_parallel_shardings(mesh)
        batch = _random_batch(batch_size=4)
        jax_batch = tuple(jnp.asarray(x) for x in batch)
        sharded = shard_batch(jax_batch, shardings["batch"])
        # Each element should be a jax.Array with the right shape
        for orig, sh in zip(batch, sharded):
            assert sh.shape == orig.shape

    def test_shard_gather_roundtrip(self):
        mesh = create_device_mesh((4,), ("data",))
        shardings = get_data_parallel_shardings(mesh)
        batch = _random_batch(batch_size=4)
        sharded = shard_batch(batch, shardings["batch"])
        gathered = tuple(gather_to_host(x) for x in sharded)
        for orig, gt in zip(batch, gathered):
            np.testing.assert_array_equal(orig, gt)

    def test_shard_preserves_values(self):
        """Sharding + gathering should preserve exact values."""
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        shardings = get_spatial_shardings(mesh)
        batch = _random_batch(batch_size=2)
        sharded = shard_batch(batch, shardings["batch"])
        for orig, sh in zip(batch, sharded):
            host = np.asarray(jax.device_get(sh))
            np.testing.assert_array_equal(orig, host)


# ==========================================================================
# Model replication tests
# ==========================================================================


class TestModelReplication:
    """Tests for replicate_model."""

    def test_replicate_model_params(self):
        from neuralwave_jax.architecture import build_standard_jax_model

        mesh = create_device_mesh((4,), ("data",))
        model = build_standard_jax_model(CONFIG_NAME, rng_seed=0)
        lon, lat, theta, freq = _wave_environment()
        model.set_wave_environment(lon, lat, theta, freq)
        replicate_model(model, mesh)

        # All parameters should be on-mesh replicated arrays
        state = nnx.state(model, nnx.Param)
        leaves = jtu.tree_leaves(state)
        assert len(leaves) > 0
        for leaf in leaves:
            if isinstance(leaf, jax.Array):
                assert leaf.sharding is not None


# ==========================================================================
# setup_distributed integration test
# ==========================================================================


class TestSetupDistributed:
    """Tests for the one-shot setup_distributed helper."""

    def test_setup_1d(self):
        mesh, shardings = setup_distributed("4")
        assert mesh.shape == {"data": 4}
        assert "batch" in shardings

    def test_setup_2d(self):
        mesh, shardings = setup_distributed("2,2", "data,spatial")
        assert mesh.shape == {"data": 2, "spatial": 2}

    def test_setup_custom_axes(self):
        mesh, shardings = setup_distributed("2,2", "dp,sp")
        assert mesh.axis_names == ("dp", "sp")


# ==========================================================================
# SPMD computation consistency test
# ==========================================================================


class TestSPMDConsistency:
    """Verify that sharded computation produces same results as single-device."""

    @pytest.mark.consistency
    def test_matmul_sharded_vs_single(self):
        """Simple matmul: sharded batch vs. single-device should match."""
        key = jax.random.PRNGKey(0)
        A = jax.random.normal(key, (4, 8, 8))
        B = jax.random.normal(jax.random.PRNGKey(1), (4, 8, 8))

        # Single-device result
        result_single = jnp.matmul(A, B)

        # Sharded result
        mesh = create_device_mesh((4,), ("data",))
        sh = NamedSharding(mesh, PartitionSpec("data", None, None))
        A_sh = jax.device_put(A, sh)
        B_sh = jax.device_put(B, sh)

        @jax.jit
        def matmul(a, b):
            return jnp.matmul(a, b)

        result_sharded = matmul(A_sh, B_sh)
        result_host = np.asarray(jax.device_get(result_sharded))

        np.testing.assert_allclose(
            result_host, np.asarray(result_single), atol=1e-5, rtol=1e-5
        )

    @pytest.mark.consistency
    def test_wave_parameter_computation_with_sharded_spectra(self):
        """Wave-parameter helpers must accept sharded spectra with replicated freq/theta."""
        rng = np.random.default_rng(123)
        spectra = rng.random((4, GRID_SHAPE[0], GRID_SHAPE[1], SPEC_SHAPE[0], SPEC_SHAPE[1]), dtype=np.float32)
        freq = np.geomspace(0.05, 0.5, SPEC_SHAPE[1]).astype(np.float32)
        theta_deg = np.linspace(7.5, 352.5, SPEC_SHAPE[0], dtype=np.float32)

        single_result = compute_wave_parameters_jax(spectra, freq, theta_deg, theta_in_degrees=True)

        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        sharding = NamedSharding(mesh, PartitionSpec("data", "spatial", None, None, None))
        spectra_sharded = jax.device_put(jnp.asarray(spectra), sharding)
        sharded_result = compute_wave_parameters_jax(spectra_sharded, freq, theta_deg, theta_in_degrees=True)

        for key in ("swh", "mwd", "mwp"):
            np.testing.assert_allclose(
                np.asarray(jax.device_get(sharded_result[key])),
                np.asarray(single_result[key]),
                atol=1e-5,
                rtol=1e-5,
            )

    @pytest.mark.consistency
    def test_model_forward_sharded_vs_single(self):
        """Model forward pass: sharded batch should match single-device."""
        from neuralwave_jax.architecture import build_standard_jax_model
        from training.jax_training import compute_loss

        model = build_standard_jax_model(CONFIG_NAME, rng_seed=42)
        lon, lat, theta, freq = _wave_environment()
        model.set_wave_environment(lon, lat, theta, freq)

        batch = _random_batch(batch_size=4, lead_time=1)
        jax_batch = tuple(jnp.asarray(x) for x in batch)

        # Single-device forward
        loss_single, _ = compute_loss(model, jax_batch)
        loss_single_val = float(loss_single)

        # Sharded forward
        mesh = create_device_mesh((4,), ("data",))
        replicate_model(model, mesh)
        shardings = get_data_parallel_shardings(mesh)
        sharded_batch = shard_batch(jax_batch, shardings["batch"])

        loss_sharded, _ = compute_loss(model, sharded_batch)
        loss_sharded_val = float(loss_sharded)

        # Sharded loss should be close (floating point reduction order may differ)
        np.testing.assert_allclose(
            loss_sharded_val, loss_single_val, atol=1e-4, rtol=1e-4
        )


# ==========================================================================
# build_step_shardings tests
# ==========================================================================


class TestBuildStepShardings:
    """Tests for build_step_shardings used by E2E streaming inference."""

    def test_1d_mesh_keys(self):
        mesh = create_device_mesh((4,), ("data",))
        sh = build_step_shardings(mesh)
        assert set(sh.keys()) == {"spectra", "forcing", "bathy", "mask"}

    def test_1d_mesh_spectra_rank(self):
        mesh = create_device_mesh((4,), ("data",))
        sh = build_step_shardings(mesh)
        assert len(sh["spectra"].spec) == 5
        assert sh["spectra"].spec == PartitionSpec(None, "data", None, None, None)

    def test_1d_mesh_forcing_rank(self):
        mesh = create_device_mesh((4,), ("data",))
        sh = build_step_shardings(mesh)
        assert len(sh["forcing"].spec) == 4
        assert sh["forcing"].spec == PartitionSpec(None, "data", None, None)

    def test_2d_mesh_spatial_axis(self):
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        sh = build_step_shardings(mesh)
        assert sh["spectra"].spec == PartitionSpec(None, "spatial", None, None, None)
        assert sh["forcing"].spec == PartitionSpec(None, "spatial", None, None)

    def test_batch_one_e2e_step_can_be_placed_on_2d_mesh(self):
        mesh = create_device_mesh((2, 2), ("data", "spatial"))
        sh = build_step_shardings(mesh)

        spectra = np.random.default_rng(0).random((1, *GRID_SHAPE, *SPEC_SHAPE), dtype=np.float32)
        forcing = np.random.default_rng(1).random((1, GRID_SHAPE[0], GRID_SHAPE[1], 3), dtype=np.float32)
        bathy = np.random.default_rng(2).random((1, GRID_SHAPE[0], GRID_SHAPE[1]), dtype=np.float32)
        mask = np.ones((1, 1, GRID_SHAPE[0], GRID_SHAPE[1], 1), dtype=bool)

        spectra_sh = jax.device_put(jnp.asarray(spectra), sh["spectra"])
        forcing_sh = jax.device_put(jnp.asarray(forcing), sh["forcing"])
        bathy_sh = jax.device_put(jnp.asarray(bathy), sh["bathy"])
        mask_sh = jax.device_put(jnp.asarray(mask), sh["mask"])

        assert spectra_sh.shape == spectra.shape
        assert forcing_sh.shape == forcing.shape
        assert bathy_sh.shape == bathy.shape
        assert mask_sh.shape == mask.shape


# ==========================================================================
# place_step_data tests
# ==========================================================================


class TestPlaceStepData:
    """Tests for place_step_data from inference.jax_core."""

    def test_single_device_path(self):
        """When sharding=None, falls back to align_to_model_device."""
        from neuralwave_jax.architecture import build_standard_jax_model

        model = build_standard_jax_model(CONFIG_NAME, rng_seed=0)
        lon, lat, theta, freq = _wave_environment()
        model.set_wave_environment(lon, lat, theta, freq)

        data = np.random.default_rng(0).random((2, 4, 3, 3), dtype=np.float32)
        result = place_step_data(data, model, sharding=None)
        assert isinstance(result, jax.Array)
        np.testing.assert_array_equal(np.asarray(result), data)

    def test_distributed_path(self):
        """When sharding is provided, data is placed with that sharding."""
        from neuralwave_jax.architecture import build_standard_jax_model

        mesh = create_device_mesh((4,), ("data",))
        model = build_standard_jax_model(CONFIG_NAME, rng_seed=0)
        lon, lat, theta, freq = _wave_environment()
        model.set_wave_environment(lon, lat, theta, freq)
        replicate_model(model, mesh)

        sh = build_step_shardings(mesh)
        data = np.random.default_rng(0).random(
            (4, *GRID_SHAPE, *SPEC_SHAPE), dtype=np.float32
        )
        result = place_step_data(data, model, sharding=sh["spectra"])
        assert isinstance(result, jax.Array)
        assert result.shape == data.shape
        np.testing.assert_array_equal(np.asarray(result), data)
