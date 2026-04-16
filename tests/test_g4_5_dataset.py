# -*- coding: utf-8 -*-
"""Gate 4.5A dataset consistency tests for NumPy-only JAX data infra."""

from __future__ import annotations

import builtins
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataset_source import StepWiseDataProvider as TorchStepWiseDataProvider
from dataset_source import WaveInferDataset as TorchWaveInferDataset
from dataset_source import WaveSequenceDataset as TorchWaveSequenceDataset
from dataset_source_jax import StepWiseDataProvider as JaxStepWiseDataProvider
from dataset_source_jax import WaveInferDataset as JaxWaveInferDataset
from dataset_source_jax import WaveSequenceDataset as JaxWaveSequenceDataset


DEMO_SPECTRUM_DIR = Path(PROJECT_ROOT) / "examples" / "data" / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"
LEAD_TIME = 2


def _require_demo_files() -> None:
    required = [DEMO_SPECTRUM_DIR, DEMO_WAVE_NC, DEMO_WIND_NC]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        pytest.skip(f"demo data unavailable: {missing}")


def _load_demo_time_index() -> pd.DatetimeIndex:
    _require_demo_files()
    with xr.open_dataset(DEMO_WAVE_NC) as dataset:
        time_key = "time" if "time" in dataset.coords else "valid_time"
        return pd.to_datetime(dataset[time_key].values)


def _dataset_kwargs(lead_time: int = LEAD_TIME) -> dict:
    return {
        "spectrum_root_dir": str(DEMO_SPECTRUM_DIR),
        "wave_nc_path": str(DEMO_WAVE_NC),
        "wind_nc_path": str(DEMO_WIND_NC),
        "indices": [0],
        "time_index": _load_demo_time_index(),
        "lead_time": lead_time,
        "rescale_forcings": False,
        "norm_stats_path": None,
        "sparse_mask_path": None,
    }


def _provider_kwargs() -> dict:
    return {
        "spectrum_root_dir": str(DEMO_SPECTRUM_DIR),
        "wave_nc_path": str(DEMO_WAVE_NC),
        "wind_nc_path": str(DEMO_WIND_NC),
        "rescale_forcings": False,
        "norm_stats_path": None,
    }


def _close_dataset(dataset) -> None:
    dataset.ds_wave.close()
    dataset.ds_wind.close()
    if getattr(dataset, "sparse_mask_ds", None) is not None:
        dataset.sparse_mask_ds.close()


def _assert_numpy_sample_matches_torch(jax_sample, torch_sample) -> None:
    for idx in range(6):
        assert isinstance(jax_sample[idx], np.ndarray)
        np.testing.assert_array_equal(jax_sample[idx], torch_sample[idx].numpy())
    assert jax_sample[6] == torch_sample[6]


@pytest.mark.consistency
def test_wave_sequence_dataset_output_consistency():
    torch_dataset = TorchWaveSequenceDataset(**_dataset_kwargs())
    jax_dataset = JaxWaveSequenceDataset(**_dataset_kwargs())
    try:
        _assert_numpy_sample_matches_torch(jax_dataset[0], torch_dataset[0])
    finally:
        _close_dataset(torch_dataset)
        _close_dataset(jax_dataset)


@pytest.mark.consistency
def test_wave_infer_dataset_output_consistency():
    torch_dataset = TorchWaveInferDataset(**_dataset_kwargs())
    jax_dataset = JaxWaveInferDataset(**_dataset_kwargs())
    try:
        _assert_numpy_sample_matches_torch(jax_dataset[0], torch_dataset[0])
    finally:
        _close_dataset(torch_dataset)
        _close_dataset(jax_dataset)


@pytest.mark.consistency
def test_stepwise_provider_output_consistency():
    time_index = _load_demo_time_index()
    torch_provider = TorchStepWiseDataProvider(**_provider_kwargs())
    jax_provider = JaxStepWiseDataProvider(**_provider_kwargs())
    try:
        torch_initial = torch_provider.load_initial_spectrum(time_index[0])
        jax_initial = jax_provider.load_initial_spectrum(time_index[0])
        assert isinstance(jax_initial, np.ndarray)
        np.testing.assert_array_equal(jax_initial, torch_initial.numpy())

        torch_step = torch_provider.load_step_data(time_index[1])
        jax_step = jax_provider.load_step_data(time_index[1])
        for key in ("spec_label", "forcings", "bathy", "mask"):
            assert isinstance(jax_step[key], np.ndarray)
            np.testing.assert_array_equal(jax_step[key], torch_step[key].numpy())
    finally:
        _close_dataset(torch_provider)
        _close_dataset(jax_provider)


def test_dataset_source_jax_no_torch_import(monkeypatch):
    module_path = Path(PROJECT_ROOT) / "dataset_source_jax.py"
    source = module_path.read_text(encoding="utf-8")
    assert "import torch" not in source
    assert "from torch.utils.data import Dataset" not in source

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("dataset_source_jax.py must not import torch")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    spec = importlib.util.spec_from_file_location("dataset_source_jax_isolated", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "WaveSequenceDataset")