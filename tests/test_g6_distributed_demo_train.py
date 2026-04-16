# -*- coding: utf-8 -*-
"""Gate 6 real-demo distributed training smoke test."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Configure 4 logical CPU devices before importing JAX.
if "jax" not in sys.modules:
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
    )

import jax
import numpy as np
import pandas as pd
import pytest
import xarray as xr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataloader_source_jax import create_train_val_dataloaders_from_source
from neuralwave_jax.architecture import create_jax_model_from_gin
from training.distributed_training import distributed_train_epoch, distributed_train_model
from training.jax_training import create_optimizer, set_global_seed
from utils.distributed import replicate_model, setup_distributed
from utils.distributed_padding import create_spatial_padding_plan_for_mesh, pad_model_spatial_metadata


pytestmark = pytest.mark.skipif(
    jax.device_count() < 4,
    reason=(
        f"Need ≥ 4 devices but only {jax.device_count()} available. "
        "Run standalone with XLA_FLAGS='--xla_force_host_platform_device_count=4'"
    ),
)


DEMO_SPECTRUM_DIR = Path(PROJECT_ROOT) / "examples" / "data" / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"
CONFIG_NAME = "model_mlpParam_c5_sdnEmb2_NNTend_sampling"


def _require_demo_files() -> None:
    required = [DEMO_SPECTRUM_DIR, DEMO_WAVE_NC, DEMO_WIND_NC]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        pytest.skip(f"demo data unavailable: {missing}")


def _demo_source_window() -> tuple[str, str]:
    _require_demo_files()
    with xr.open_dataset(DEMO_WAVE_NC) as dataset:
        time_key = "time" if "time" in dataset.coords else "valid_time"
        time_index = pd.to_datetime(dataset[time_key].values)
    return str(time_index[0]), str(time_index[47])


def _default_theta() -> np.ndarray:
    return ((180.0 - np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)) % 360.0) * np.pi / 180.0


def _default_freq() -> np.ndarray:
    return (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(0, 30))).astype(np.float32)


def _close_loader_sources(loader) -> None:
    dataset = loader.dataset
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


@pytest.mark.consistency
def test_real_demo_distributed_train_epoch_one_batch_runs():
    start_date, end_date = _demo_source_window()
    set_global_seed(42)

    train_loader, val_loader = create_train_val_dataloaders_from_source(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=3,
        batch_size=2,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )

    try:
        first_batch = next(iter(train_loader))
        lon = np.asarray(train_loader.dataset.spec_lon, dtype=np.float32)
        lat = np.asarray(train_loader.dataset.spec_lat, dtype=np.float32)

        model = create_jax_model_from_gin(CONFIG_NAME)
        model.set_wave_environment(
            lon=lon,
            lat=lat,
            theta=_default_theta(),
            freq=_default_freq(),
        )
        optimizer, schedule = create_optimizer(
            model,
            learning_rate=5e-4,
            step_size=20,
            gamma=0.5,
            steps_per_epoch=1,
        )

        mesh, shardings = setup_distributed("1,2,2")
        padding_plan = create_spatial_padding_plan_for_mesh((len(lon), len(lat)), mesh)
        if not padding_plan.is_noop:
            pad_model_spatial_metadata(model, padding_plan)
        replicate_model(model, mesh)

        metrics = distributed_train_epoch(
            mesh,
            shardings["batch"],
            [first_batch],
            model,
            optimizer,
            schedule=schedule,
            show_progress=False,
            padding_plan=padding_plan,
        )

        assert metrics["num_batches"] == 1
        assert np.isfinite(metrics["loss"])
        assert np.isfinite(metrics["grad_norm"])
        assert metrics["sample_count"] == 2
    finally:
        _close_loader_sources(train_loader)
        _close_loader_sources(val_loader)


@pytest.mark.slow
def test_real_demo_distributed_train_one_epoch_runs(tmp_path):
    start_date, end_date = _demo_source_window()
    set_global_seed(42)

    train_loader, val_loader = create_train_val_dataloaders_from_source(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=3,
        batch_size=2,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )

    try:
        lon = np.asarray(train_loader.dataset.spec_lon, dtype=np.float32)
        lat = np.asarray(train_loader.dataset.spec_lat, dtype=np.float32)

        model = create_jax_model_from_gin(CONFIG_NAME)
        model.set_wave_environment(
            lon=lon,
            lat=lat,
            theta=_default_theta(),
            freq=_default_freq(),
        )
        optimizer, schedule = create_optimizer(
            model,
            learning_rate=5e-4,
            step_size=20,
            gamma=0.5,
            steps_per_epoch=len(train_loader),
        )

        mesh, shardings = setup_distributed("1,2,2")
        padding_plan = create_spatial_padding_plan_for_mesh((len(lon), len(lat)), mesh)
        if not padding_plan.is_noop:
            pad_model_spatial_metadata(model, padding_plan)
        replicate_model(model, mesh)

        checkpoint_dir = tmp_path / "best_checkpoint"
        history = distributed_train_model(
            mesh=mesh,
            batch_shardings=shardings["batch"],
            train_batches=train_loader,
            val_batches=val_loader,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            epochs=1,
            patience=2,
            checkpoint_dir=checkpoint_dir,
            show_progress=False,
            padding_plan=padding_plan,
        )

        assert len(history["train_loss"]) == 1
        assert len(history["val_loss"]) == 1
        assert np.isfinite(history["train_loss"][0])
        assert np.isfinite(history["val_loss"][0])
        assert np.isfinite(history["grad_norm"][0])
        assert checkpoint_dir.exists()
    finally:
        _close_loader_sources(train_loader)
        _close_loader_sources(val_loader)