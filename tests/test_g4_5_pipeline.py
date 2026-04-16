# -*- coding: utf-8 -*-
"""Gate 4.5C pipeline integration tests for JAX-native data infra."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataloader_source import create_infer_dataloader as create_infer_dataloader_torch
from dataloader_source import create_train_val_dataloaders_from_source as create_train_val_dataloaders_from_source_torch
from dataloader_source_jax import create_infer_dataloader as create_infer_dataloader_jax
from dataloader_source_jax import create_train_val_dataloaders_from_source as create_train_val_dataloaders_from_source_jax
from inference import create_inference_model, run_batch_inference
from training.jax_bridge import contains_torch_tensors, stage_batch
from training.jax_training import compute_loss


DEMO_SPECTRUM_DIR = Path(PROJECT_ROOT) / "examples" / "data" / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"
CONFIG_NAME = "model_mlpParam_c5_sdnEmb2_NNTend"


def _default_theta_deg() -> np.ndarray:
    return np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)


def _default_freq() -> np.ndarray:
    return (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(0, 30))).astype(np.float32)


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
    return str(time_index[0]), str(time_index[23])


def _demo_time_index() -> pd.DatetimeIndex:
    _require_demo_files()
    with xr.open_dataset(DEMO_WAVE_NC) as dataset:
        time_key = "time" if "time" in dataset.coords else "valid_time"
        return pd.to_datetime(dataset[time_key].values)


def _close_loader_sources(loader) -> None:
    dataset = loader.dataset
    close = getattr(dataset, "close", None)
    if callable(close):
        close()
        return
    if getattr(dataset, "ds_wave", None) is not None:
        dataset.ds_wave.close()
    if getattr(dataset, "ds_wind", None) is not None:
        dataset.ds_wind.close()


@pytest.mark.consistency
def test_train_jax_no_torch_dataloader_import():
    source = (Path(PROJECT_ROOT) / "train_jax.py").read_text(encoding="utf-8")
    assert "from dataloader_source import" not in source
    assert "from dataloader_source_jax import" in source


@pytest.mark.consistency
def test_inference_jax_entrypoints_use_jax_data_sources():
    source_file = (Path(PROJECT_ROOT) / "inference_jax_from_source.py").read_text(encoding="utf-8")
    e2e_file = (Path(PROJECT_ROOT) / "inference_E2E_jax.py").read_text(encoding="utf-8")
    assert "from dataloader_source import" not in source_file
    assert "from dataloader_source_jax import create_infer_dataloader" in source_file
    assert "from dataset_source import StepWiseDataProvider" not in e2e_file
    assert "from dataset_source_jax import StepWiseDataProvider" in e2e_file


@pytest.mark.consistency
def test_new_training_loader_batches_contain_no_torch_tensors():
    start_date, end_date = _demo_source_window()
    train_loader, val_loader = create_train_val_dataloaders_from_source_jax(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=2,
        batch_size=1,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )
    try:
        batch = next(iter(val_loader))
        assert not contains_torch_tensors(batch)
        staged = stage_batch(batch[:6], allow_torch=False)
        for leaf in jax.tree_util.tree_leaves(staged):
            assert isinstance(leaf, jax.Array)
    finally:
        _close_loader_sources(train_loader)
        _close_loader_sources(val_loader)


@pytest.mark.consistency
def test_no_torch_tensor_in_data_flow():
    torch_batch = (torch.zeros((1, 1, 2, 2, 24, 30)),)
    with pytest.raises(TypeError, match="torch.Tensor"):
        stage_batch(torch_batch, allow_torch=False)


@pytest.mark.consistency
def test_full_training_epoch_jax_pipeline_matches_old_batch_loss():
    start_date, end_date = _demo_source_window()
    old_train_loader, old_val_loader = create_train_val_dataloaders_from_source_torch(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=2,
        batch_size=1,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )
    new_train_loader, new_val_loader = create_train_val_dataloaders_from_source_jax(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=2,
        batch_size=1,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )
    try:
        old_batch = next(iter(old_val_loader))
        new_batch = next(iter(new_val_loader))
        model = create_inference_model(
            config_name=CONFIG_NAME,
            config_dir=None,
            checkpoint_dir=None,
            lon=np.asarray(new_val_loader.dataset.spec_lon, dtype=np.float32),
            lat=np.asarray(new_val_loader.dataset.spec_lat, dtype=np.float32),
            theta_deg=_default_theta_deg(),
            freq=_default_freq(),
        )
        old_loss = float(compute_loss(model, stage_batch(old_batch[:6]))[0])
        new_loss = float(compute_loss(model, stage_batch(new_batch[:6], allow_torch=False))[0])
        np.testing.assert_allclose(new_loss, old_loss, atol=1e-6, rtol=1e-6)
    finally:
        _close_loader_sources(old_train_loader)
        _close_loader_sources(old_val_loader)
        _close_loader_sources(new_train_loader)
        _close_loader_sources(new_val_loader)


@pytest.mark.consistency
def test_inference_source_jax_pipeline_matches_old_pipeline():
    time_index = _demo_time_index()
    old_loader = create_infer_dataloader_torch(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        sample_indices=[0],
        time_index=time_index,
        lead_time=2,
        batch_size=1,
        num_workers=0,
    )
    new_loader = create_infer_dataloader_jax(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        sample_indices=[0],
        time_index=time_index,
        lead_time=2,
        batch_size=1,
        num_workers=0,
    )
    try:
        old_batch = next(iter(old_loader))
        new_batch = next(iter(new_loader))
        assert not contains_torch_tensors(new_batch)
        model = create_inference_model(
            config_name=CONFIG_NAME,
            config_dir=None,
            checkpoint_dir=None,
            lon=np.asarray(new_loader.dataset.spec_lon, dtype=np.float32),
            lat=np.asarray(new_loader.dataset.spec_lat, dtype=np.float32),
            theta_deg=_default_theta_deg(),
            freq=_default_freq(),
        )
        old_result = run_batch_inference(
            model,
            old_batch,
            freq=_default_freq(),
            theta_deg=_default_theta_deg(),
            include_stokes=False,
            export_predictions=True,
            export_labels=True,
            transfer_stats={"host_transfer_count": 0, "host_transfer_bytes": 0},
        )
        new_result = run_batch_inference(
            model,
            new_batch,
            freq=_default_freq(),
            theta_deg=_default_theta_deg(),
            include_stokes=False,
            export_predictions=True,
            export_labels=True,
            transfer_stats={"host_transfer_count": 0, "host_transfer_bytes": 0},
        )
        np.testing.assert_array_equal(new_result["predictions"], old_result["predictions"])
        np.testing.assert_array_equal(new_result["labels"], old_result["labels"])
        for key in ("swh", "mwd", "mwp"):
            np.testing.assert_array_equal(new_result["pred_params"][key], old_result["pred_params"][key])
            np.testing.assert_array_equal(new_result["label_params"][key], old_result["label_params"][key])
    finally:
        _close_loader_sources(old_loader)
        _close_loader_sources(new_loader)