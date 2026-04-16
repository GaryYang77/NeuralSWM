# -*- coding: utf-8 -*-
"""Tests for the JAX E2E streaming inference threading pipeline.

Covers:
- StepDataPrefetcher: basic flow, error propagation, early close
- AsyncPostProcessor: basic flow, backpressure, error propagation
- EvalMonitor: stage timing
- StokesCache: numerical consistency with full compute_stokes_drift_vector_jax
- _postprocess_one_step: RMSE + file save
- NC write-lock safety under concurrent writes
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from inference.jax_streaming import AsyncPostProcessor, EvalMonitor, StepDataPrefetcher
from inference.jax_core import (
    StokesCache,
    compute_stokes_drift_vector_jax,
    fast_stokes_drift,
    precompute_stokes_weights,
)


# ---------------------------------------------------------------------------
#  Fixtures
# ---------------------------------------------------------------------------

class _MockProvider:
    """Minimal mock of StepWiseDataProvider.load_step_data()."""

    def __init__(self, n: int, *, delay: float = 0.0, fail_at: int | None = None):
        self._n = n
        self._delay = delay
        self._fail_at = fail_at
        self._call_count = 0

    def load_step_data(self, timestamp):
        idx = self._call_count
        self._call_count += 1
        if self._fail_at is not None and idx == self._fail_at:
            raise RuntimeError(f"Simulated I/O error at index {idx}")
        if self._delay > 0:
            time.sleep(self._delay)
        return {
            "forcings": np.random.randn(1, 1, 4, 4, 3).astype(np.float32),
            "bathy": np.random.randn(1, 1, 4, 4).astype(np.float32),
            "spec_label": np.random.randn(1, 1, 4, 4, 24, 30).astype(np.float32),
            "mask": np.ones((1, 1, 4, 4, 1), dtype=np.float32),
            "timestamp": str(timestamp),
        }


def _make_target_times(n: int):
    return pd.date_range("2023-01-01 01:00:00", periods=n, freq="h")


# ---------------------------------------------------------------------------
#  StepDataPrefetcher tests
# ---------------------------------------------------------------------------

class TestStepDataPrefetcher:

    def test_basic_flow(self):
        """Prefetcher yields correct number of dicts, matching sync load."""
        n = 5
        provider = _MockProvider(n)
        times = _make_target_times(n)
        prefetcher = StepDataPrefetcher(provider, times)
        prefetcher.start()
        results = []
        for _ in range(n):
            results.append(prefetcher.get())
        prefetcher.close()
        assert len(results) == n
        for r in results:
            assert "forcings" in r and "mask" in r

    def test_error_propagation(self):
        """Errors in the provider thread propagate to the consumer."""
        n = 5
        provider = _MockProvider(n, fail_at=2)
        times = _make_target_times(n)
        prefetcher = StepDataPrefetcher(provider, times)
        prefetcher.start()
        # First 2 succeed
        prefetcher.get()
        prefetcher.get()
        # Third should raise
        with pytest.raises(RuntimeError, match="Simulated I/O error"):
            prefetcher.get()
        prefetcher.close()

    def test_close_early(self):
        """Closing early does not hang or crash."""
        n = 100
        provider = _MockProvider(n, delay=0.05)
        times = _make_target_times(n)
        prefetcher = StepDataPrefetcher(provider, times)
        prefetcher.start()
        # Only consume a few
        prefetcher.get()
        prefetcher.get()
        # Close without consuming the rest — should not hang
        prefetcher.close()

    def test_with_spatial_transform(self):
        """spatial_transform_fn is applied in the prefetch thread."""
        n = 3
        provider = _MockProvider(n)
        times = _make_target_times(n)
        transform_called = []

        def dummy_transform(step_data):
            transform_called.append(1)
            step_data["transformed"] = True
            return step_data

        prefetcher = StepDataPrefetcher(provider, times, spatial_transform_fn=dummy_transform)
        prefetcher.start()
        for _ in range(n):
            r = prefetcher.get()
            assert r.get("transformed") is True
        prefetcher.close()
        assert len(transform_called) == n


# ---------------------------------------------------------------------------
#  AsyncPostProcessor tests
# ---------------------------------------------------------------------------

class TestAsyncPostProcessor:

    def test_basic_flow(self):
        """Submit tasks, drain, and collect all results."""
        pp = AsyncPostProcessor(max_workers=2, max_outstanding=4)
        n = 10
        for i in range(n):
            pp.submit(lambda x: {"step": x}, i)
        pp.drain()
        results = pp.try_collect()
        pp.shutdown()
        assert len(results) == n
        steps = sorted(r["step"] for r in results)
        assert steps == list(range(n))

    def test_backpressure(self):
        """Semaphore blocks submit when max_outstanding is reached."""
        max_outstanding = 2
        pp = AsyncPostProcessor(max_workers=1, max_outstanding=max_outstanding)
        barrier = threading.Event()

        def slow_task(idx):
            barrier.wait(timeout=5)
            return {"idx": idx}

        # Submit max_outstanding tasks — they block on the barrier
        for i in range(max_outstanding):
            pp.submit(slow_task, i)

        # Next submit should block (try with a short timeout)
        submit_succeeded = threading.Event()

        def try_submit():
            pp.submit(slow_task, max_outstanding)
            submit_succeeded.set()

        t = threading.Thread(target=try_submit)
        t.start()

        # Give the thread a moment — it should NOT complete yet
        time.sleep(0.2)
        assert not submit_succeeded.is_set(), "submit should be blocked by backpressure"

        # Release the barrier, allowing tasks to finish
        barrier.set()
        t.join(timeout=5)
        assert submit_succeeded.is_set()

        pp.drain()
        pp.shutdown()

    def test_error_propagation(self):
        """First exception in a worker is re-raised on drain()."""
        pp = AsyncPostProcessor(max_workers=2, max_outstanding=4)

        def bad_task():
            raise ValueError("worker boom")

        pp.submit(bad_task)
        with pytest.raises(ValueError, match="worker boom"):
            pp.drain()
        pp.shutdown()

    def test_get_snapshot(self):
        """Snapshot counters reflect submitted/completed state."""
        pp = AsyncPostProcessor(max_workers=2, max_outstanding=8)
        pp.submit(lambda: {"ok": True})
        pp.drain()
        snap = pp.get_snapshot()
        assert snap["submitted"] == 1
        assert snap["completed"] == 1
        assert snap["outstanding"] == 0
        pp.shutdown()


# ---------------------------------------------------------------------------
#  EvalMonitor tests
# ---------------------------------------------------------------------------

class TestEvalMonitor:

    def test_basic_timing(self):
        """Stages record positive elapsed time."""
        mon = EvalMonitor()
        mon.start_step()
        time.sleep(0.02)
        mon.end_stage("pre")
        time.sleep(0.02)
        mon.end_stage("infer")
        time.sleep(0.02)
        mon.end_stage("post")
        avgs = mon.get_averages()
        assert "pre" in avgs and "infer" in avgs and "post" in avgs
        for stage in ("pre", "infer", "post"):
            assert avgs[stage] > 0, f"Stage {stage} should have positive time"

    def test_multiple_steps(self):
        """Averages accumulate over multiple steps."""
        mon = EvalMonitor()
        for _ in range(3):
            mon.start_step()
            time.sleep(0.01)
            mon.end_stage("pre")
            time.sleep(0.01)
            mon.end_stage("infer")
        avgs = mon.get_averages()
        assert avgs["pre"] > 0
        assert avgs["infer"] > 0

    def test_reset(self):
        """Reset clears all accumulated data."""
        mon = EvalMonitor()
        mon.start_step()
        time.sleep(0.01)
        mon.end_stage("pre")
        mon.reset()
        avgs = mon.get_averages()
        assert len(avgs) == 0


# ---------------------------------------------------------------------------
#  Stokes cache consistency tests
# ---------------------------------------------------------------------------

class TestStokesCache:

    @pytest.fixture()
    def stokes_setup(self):
        np.random.seed(42)
        W, H, D, F = 4, 5, 24, 30
        freq = (np.full(F, 0.03453, dtype=np.float32) * (1.1 ** np.arange(F))).astype(np.float32)
        theta_deg = np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)
        depth_2d = np.random.uniform(5.0, 200.0, (W, H)).astype(np.float32)
        spectra = np.random.exponential(0.01, (1, W, H, D, F)).astype(np.float32)
        return freq, theta_deg, depth_2d, spectra

    def test_stokes_cache_consistency(self, stokes_setup):
        """fast_stokes_drift with cache matches full compute_stokes_drift_vector_jax."""
        freq, theta_deg, depth_2d, spectra = stokes_setup

        # Full JAX computation (with Newton iteration every call)
        depth_3d = depth_2d[np.newaxis, :, :]  # (1, W, H)
        full_result = compute_stokes_drift_vector_jax(
            jnp.asarray(spectra), jnp.asarray(freq), jnp.asarray(theta_deg),
            jnp.asarray(depth_3d), theta_in_degrees=True,
        )
        full_u = np.asarray(full_result["stokes_u"])
        full_v = np.asarray(full_result["stokes_v"])

        # Cached path (Newton once, then fast multiply)
        cache = precompute_stokes_weights(freq, theta_deg, depth_2d)
        fast_result = fast_stokes_drift(spectra, cache)

        np.testing.assert_allclose(fast_result["stokes_u"], full_u, atol=1e-5, rtol=1e-4,
                                   err_msg="Stokes u_st mismatch: cached vs full")
        np.testing.assert_allclose(fast_result["stokes_v"], full_v, atol=1e-5, rtol=1e-4,
                                   err_msg="Stokes v_st mismatch: cached vs full")

    def test_stokes_cache_types(self, stokes_setup):
        """StokesCache fields have correct shapes and dtypes."""
        freq, theta_deg, depth_2d, _ = stokes_setup
        cache = precompute_stokes_weights(freq, theta_deg, depth_2d)
        W, H = depth_2d.shape
        D, F = len(theta_deg), len(freq)
        assert cache.weight_full.shape == (1, W, H, 1, F)
        assert cache.cos_term.shape == (1, 1, 1, D, 1)
        assert cache.sin_term.shape == (1, 1, 1, D, 1)
        assert cache.weight_full.dtype == np.float32


# ---------------------------------------------------------------------------
#  _postprocess_one_step test
# ---------------------------------------------------------------------------

class TestPostprocessOneStep:

    def test_postprocess_saves_and_returns_metrics(self):
        """_postprocess_one_step computes RMSE and saves IWP files."""
        from inference_E2E_jax import _postprocess_one_step

        W, H = 4, 5
        pred_params_host = {
            "swh": np.random.rand(1, W, H).astype(np.float32),
            "mwd": np.random.rand(1, W, H).astype(np.float32) * 360,
            "mwp": np.random.rand(1, W, H).astype(np.float32) * 10,
        }
        label_params_host = {
            "swh": np.random.rand(1, W, H).astype(np.float32),
            "mwd": np.random.rand(1, W, H).astype(np.float32) * 360,
            "mwp": np.random.rand(1, W, H).astype(np.float32) * 10,
        }
        mask_host = np.ones((W, H), dtype=np.float32)
        ds_info = {
            "lon": np.arange(W, dtype=np.float32),
            "lat": np.arange(H, dtype=np.float32),
            "theta": np.arange(7.5, 352.5 + 15, 15, dtype=np.float32),
            "freq": (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(30))).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            for sub in ("integral_parameters/prediction", "integral_parameters/label", "checkpoint_spectra", "metrics"):
                os.makedirs(os.path.join(tmpdir, sub), exist_ok=True)

            result = _postprocess_one_step(
                pred_params_host=pred_params_host,
                label_params_host=label_params_host,
                spec_pred_np=None,
                mask_host=mask_host,
                current_time=pd.Timestamp("2023-01-01 01:00:00"),
                step_idx=0,
                total_steps=10,
                has_nan=False,
                ds_info=ds_info,
                results_dir=tmpdir,
                resolved_output={"swh", "mwd", "mwp"},
                iwp_save_interval=1,
                save_iwp_label=True,
                save_as="npz",
                save_checkpoint=False,
                stokes_cache=None,
            )

            assert "swh_rmse_m" in result
            assert "mwd_rmse_deg" in result
            assert "mwp_rmse_s" in result
            assert result["step"] == 0
            # Check files were written
            pred_files = list(Path(tmpdir, "integral_parameters", "prediction").glob("*.npz"))
            label_files = list(Path(tmpdir, "integral_parameters", "label").glob("*.npz"))
            assert len(pred_files) == 1
            assert len(label_files) == 1


# ---------------------------------------------------------------------------
#  NC write-lock safety test
# ---------------------------------------------------------------------------

class TestNCWriteLockSafety:

    def test_concurrent_nc_writes_no_crash(self):
        """Multiple threads writing NC files via _save_iwp don't crash."""
        from inference_E2E_jax import _save_iwp

        W, H = 4, 5
        ds_info = {
            "lon": np.arange(W, dtype=np.float32),
            "lat": np.arange(H, dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            pred_dir = os.path.join(tmpdir, "integral_parameters", "prediction")
            os.makedirs(pred_dir, exist_ok=True)

            errors = []

            def write_nc(hour: int):
                try:
                    params = {"swh": np.random.rand(W, H).astype(np.float32)}
                    mask = np.ones((W, H), dtype=np.float32)
                    ts = pd.Timestamp(f"2023-01-01 {hour:02d}:00:00")
                    _save_iwp(params, mask, ts, ds_info, tmpdir, "prediction", {"swh"}, "nc")
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=write_nc, args=(h,)) for h in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)

            assert len(errors) == 0, f"Concurrent NC writes failed: {errors}"
            nc_files = list(Path(pred_dir).glob("*.nc"))
            assert len(nc_files) == 8
