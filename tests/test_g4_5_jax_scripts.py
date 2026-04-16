# -*- coding: utf-8 -*-
"""Slow smoke tests for the JAX shell entrypoints on demo source data."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "examples" / "data"
DEMO_SPECTRUM_DIR = DEMO_ROOT / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = DEMO_ROOT / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = DEMO_ROOT / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"
DEMO_SPEC_NORM = DEMO_ROOT / "normalization_params" / "freq_wise_norm_SouthChinaSea_2022.nc"

SMOKE_START = "2022-01-02 00:00:00"
SMOKE_END = "2022-01-02 12:00:00"
SMOKE_LEAD_TIME = "3"
SMOKE_BATCH_SIZE = "1"
SMOKE_NUM_WORKERS = "4"
SMOKE_CONFIG = "model_mlpParam_c5_sdnEmb2_NNTend_sampling"


def _expected_e2e_steps() -> int:
    # The E2E script advances hourly and excludes the initial spectrum timestamp.
    return len(pd.date_range(start=pd.Timestamp(SMOKE_START), end=pd.Timestamp(SMOKE_END), freq="h")[1:])


def _require_demo_assets() -> None:
    required = [DEMO_SPECTRUM_DIR, DEMO_WAVE_NC, DEMO_WIND_NC, DEMO_SPEC_NORM]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        pytest.skip(f"demo assets unavailable: {missing}")


def _require_bash() -> str:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required to execute the demo shell scripts")
    return bash


def _run_script(script_name: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    bash = _require_bash()
    command = [bash, str(PROJECT_ROOT / "scripts" / script_name), *args]
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _assert_all_finite(values: dict, keys: list[str]) -> None:
    for key in keys:
        assert key in values
        assert math.isfinite(float(values[key])), f"{key} must be finite, got {values[key]!r}"


def _assert_series_all_finite(values: dict, keys: list[str]) -> None:
    for key in keys:
        assert key in values
        series = values[key]
        assert series, f"{key} must not be empty"
        for item in series:
            assert math.isfinite(float(item)), f"{key} contains non-finite value {item!r}"


@pytest.fixture(scope="module")
def jax_script_smoke_outputs(tmp_path_factory):
    _require_demo_assets()
    base_dir = tmp_path_factory.mktemp("g4_5_jax_scripts")
    train_dir = base_dir / "train"
    source_dir = base_dir / "source"
    e2e_dir = base_dir / "e2e"

    train_result = _run_script(
        "run_train_from_source_jax.sh",
        [
            "--python-bin",
            sys.executable,
            "--spectrum-dir",
            str(DEMO_SPECTRUM_DIR),
            "--wave-nc",
            str(DEMO_WAVE_NC),
            "--wind-nc",
            str(DEMO_WIND_NC),
            "--start-date",
            SMOKE_START,
            "--end-date",
            SMOKE_END,
            "--config-name",
            SMOKE_CONFIG,
            "--save-dir",
            str(train_dir),
            "--lead-time",
            SMOKE_LEAD_TIME,
            "--batch-size",
            SMOKE_BATCH_SIZE,
            "--epochs",
            "1",
            "--patience",
            "1",
            "--train-split-ratio",
            "0.75",
            "--num-workers",
            SMOKE_NUM_WORKERS,
            "--spec-norm-path",
            str(DEMO_SPEC_NORM),
        ],
    )
    checkpoint_dir = train_dir / "best_checkpoint"

    source_result = _run_script(
        "run_infer_from_source_jax.sh",
        [
            "--python-bin",
            sys.executable,
            "--spectrum-dir",
            str(DEMO_SPECTRUM_DIR),
            "--wave-nc",
            str(DEMO_WAVE_NC),
            "--wind-nc",
            str(DEMO_WIND_NC),
            "--start-date",
            SMOKE_START,
            "--end-date",
            SMOKE_END,
            "--config-name",
            SMOKE_CONFIG,
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--results-dir",
            str(source_dir),
            "--lead-time",
            SMOKE_LEAD_TIME,
            "--batch-size",
            SMOKE_BATCH_SIZE,
            "--num-workers",
            SMOKE_NUM_WORKERS,
            "--sample-indices",
            "0:4:1",
            "--output-params",
            "swh,mwd,mwp",
        ],
    )

    e2e_result = _run_script(
        "run_infer_e2e_jax.sh",
        [
            "--python-bin",
            sys.executable,
            "--spectrum-dir",
            str(DEMO_SPECTRUM_DIR),
            "--wave-nc",
            str(DEMO_WAVE_NC),
            "--wind-nc",
            str(DEMO_WIND_NC),
            "--start-date",
            SMOKE_START,
            "--end-date",
            SMOKE_END,
            "--config-name",
            SMOKE_CONFIG,
            "--checkpoint-dir",
            str(checkpoint_dir),
            "--results-dir",
            str(e2e_dir),
            "--iwp-save-interval",
            "1",
            "--output-params",
            "swh,mwd,mwp",
            "--save-as",
            "npz",
        ],
    )

    return {
        "train_dir": train_dir,
        "source_dir": source_dir,
        "e2e_dir": e2e_dir,
        "checkpoint_dir": checkpoint_dir,
        "train_result": train_result,
        "source_result": source_result,
        "e2e_result": e2e_result,
    }


@pytest.mark.slow
def test_run_train_from_source_jax_script_smoke(jax_script_smoke_outputs):
    train_dir = jax_script_smoke_outputs["train_dir"]
    train_stdout = jax_script_smoke_outputs["train_result"].stdout

    assert f"Workers: {SMOKE_NUM_WORKERS}" in train_stdout
    assert (train_dir / "best_checkpoint").exists()
    assert (train_dir / "last_checkpoint").exists()
    history_path = train_dir / "training_history.json"
    assert history_path.exists()

    history = _load_json(history_path)
    assert len(history["train_loss"]) == 1
    assert len(history["val_loss"]) == 1
    _assert_series_all_finite(history, ["train_loss", "val_loss", "learning_rate"])
    assert (train_dir / "training_visualization" / "training_curves.png").exists()
    assert (train_dir / "training_visualization" / "learning_rate_schedule.png").exists()


@pytest.mark.slow
def test_run_infer_from_source_jax_script_smoke(jax_script_smoke_outputs):
    source_dir = jax_script_smoke_outputs["source_dir"]
    source_stdout = jax_script_smoke_outputs["source_result"].stdout

    assert f"Workers: {SMOKE_NUM_WORKERS}" in source_stdout
    summary_path = source_dir / "metrics" / "summary.json"
    wave_parameters_path = source_dir / "integral_parameters" / "wave_parameters.nc"
    assert summary_path.exists()
    assert wave_parameters_path.exists()

    summary = _load_json(summary_path)
    _assert_all_finite(summary, ["swh_rmse_m", "mwd_rmse_deg", "mwp_rmse_s"])
    assert int(summary["host_transfer_count"]) > 0
    assert int(summary["host_transfer_bytes"]) > 0


@pytest.mark.slow
def test_run_infer_e2e_jax_script_smoke(jax_script_smoke_outputs):
    e2e_dir = jax_script_smoke_outputs["e2e_dir"]
    summary_path = e2e_dir / "metrics" / "summary.json"
    history_path = e2e_dir / "metrics" / "history.json"
    assert summary_path.exists()
    assert history_path.exists()

    summary = _load_json(summary_path)
    expected_steps = _expected_e2e_steps()
    assert int(summary["steps"]) == expected_steps
    assert int(summary["nan_steps"]) == 0
    _assert_all_finite(summary, ["swh_rmse_m", "mwd_rmse_deg", "mwp_rmse_s"])

    prediction_dir = e2e_dir / "integral_parameters" / "prediction"
    label_dir = e2e_dir / "integral_parameters" / "label"
    assert len(list(prediction_dir.glob("IWP_*.npz"))) == expected_steps
    assert len(list(label_dir.glob("IWP_*.npz"))) == expected_steps