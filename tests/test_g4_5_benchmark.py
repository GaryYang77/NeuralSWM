# -*- coding: utf-8 -*-
"""Gate 4.5D performance and end-to-end validation tests."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.benchmark_torch_jax import benchmark_data_pipeline, compare_full_e2e_old_vs_new, compare_full_source_inference_old_vs_new, compare_full_validation_loss_old_vs_new


@pytest.mark.consistency
@pytest.mark.slow
def test_benchmark_data_pipeline_reports_memory_reduction():
    report = benchmark_data_pipeline(measured_batches=12)
    assert report["old_loader_plus_bridge"]["estimated_resident_bytes"] > report["new_numpy_loader"]["estimated_resident_bytes"]
    assert report["new_numpy_loader"]["measured_batches"] == 12
    assert report["new_prefetch_loader"]["measured_batches"] == 12
    assert report["old_loader_plus_bridge"]["throughput_batches_per_sec"] > 0.0
    assert report["new_numpy_loader"]["throughput_batches_per_sec"] > 0.0


@pytest.mark.consistency
@pytest.mark.slow
def test_full_validation_loss_matches_old_pipeline():
    summary = compare_full_validation_loss_old_vs_new()
    assert summary["num_batches"] > 0
    np.testing.assert_allclose(summary["new_mean_loss"], summary["old_mean_loss"], atol=1e-6, rtol=1e-6)
    assert summary["max_abs_diff"] < 1e-6


@pytest.mark.consistency
@pytest.mark.slow
def test_full_source_inference_metrics_match_old_pipeline():
    summary = compare_full_source_inference_old_vs_new()
    for key in ("swh_rmse_m", "mwd_rmse_deg", "mwp_rmse_s", "host_transfer_count", "host_transfer_bytes"):
        np.testing.assert_allclose(summary["new"][key], summary["old"][key], atol=1e-6, rtol=1e-6)


@pytest.mark.consistency
@pytest.mark.slow
def test_full_e2e_metrics_match_old_pipeline():
    summary = compare_full_e2e_old_vs_new()
    for key in ("steps", "swh_rmse_m", "mwd_rmse_deg", "mwp_rmse_s", "host_transfer_count", "host_transfer_bytes", "nan_steps"):
        np.testing.assert_allclose(summary["new"][key], summary["old"][key], atol=1e-6, rtol=1e-6)