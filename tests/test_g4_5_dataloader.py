# -*- coding: utf-8 -*-
"""Gate 4.5B dataloader consistency tests for NumPy/JAX-native data infra."""

from __future__ import annotations

import builtins
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pandas as pd
import pytest
import xarray as xr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataloader_source_jax import CachedBatchDataset
from dataloader_source_jax import NumpyBatchIterator
from dataloader_source_jax import RegionBatchSampler
from dataloader_source_jax import ThreadPrefetcher
from dataloader_source_jax import create_dataloaders
from dataloader_source_jax import create_infer_dataloader
from dataloader_source_jax import create_npy_dataloaders
from dataloader_source_jax import create_train_val_dataloaders_from_multisource
from dataloader_source_jax import create_train_val_dataloaders_from_source
from dataloader_source_jax import maybe_prepare_cache


DEMO_SPECTRUM_DIR = Path(PROJECT_ROOT) / "examples" / "data" / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"


class SimpleArrayDataset:
    def __len__(self):
        return 5

    def __getitem__(self, idx):
        return (
            np.full((1, 2), idx, dtype=np.float32),
            np.array([idx, idx + 1], dtype=np.int64),
            [f"t{idx}", f"t{idx + 1}"],
        )


class DummyRegionDataset:
    def __init__(self):
        self.region_names = ["east", "west"]
        self.samples = [("east", 0), ("east", 1), ("west", 0), ("west", 1), ("west", 2)]


class CloneAwareDataset:
    def __init__(self, values=None, clone_requests=None, worker_id=-1):
        self.values = list(range(6)) if values is None else list(values)
        self.clone_requests = [] if clone_requests is None else clone_requests
        self.worker_id = worker_id

    def clone_for_worker(self, worker_id):
        self.clone_requests.append(worker_id)
        return CloneAwareDataset(self.values, self.clone_requests, worker_id=worker_id)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, idx):
        value = self.values[idx]
        return np.array([value], dtype=np.int64), np.array([self.worker_id], dtype=np.int64)


class LimitedCloneAwareDataset(CloneAwareDataset):
    def max_process_workers(self):
        return 1

    def clone_for_worker(self, worker_id):
        self.clone_requests.append(worker_id)
        return LimitedCloneAwareDataset(self.values, self.clone_requests, worker_id=worker_id)


class ProcessAwareDataset(CloneAwareDataset):
    def clone_for_worker(self, worker_id):
        self.clone_requests.append(worker_id)
        return ProcessAwareDataset(self.values, self.clone_requests, worker_id=worker_id)

    def __getitem__(self, idx):
        value = self.values[idx]
        return (
            np.array([value], dtype=np.int64),
            np.array([self.worker_id], dtype=np.int64),
            np.array([os.getpid()], dtype=np.int64),
        )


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


def _demo_source_window() -> tuple[str, str]:
    time_index = _load_demo_time_index()
    return str(time_index[0]), str(time_index[23])


def _assert_numpy_training_batch(batch, expect_region: bool = False):
    if expect_region:
        assert len(batch) == 8
    else:
        assert len(batch) == 7
    for value in batch[:6]:
        assert isinstance(value, np.ndarray)
    if expect_region:
        assert isinstance(batch[6], np.ndarray)


def _build_processed_nc(path: Path) -> None:
    batch = 6
    w = 3
    h = 2
    d = 4
    f = 5
    data = xr.Dataset(
        data_vars={
            "wave_spectrum": (("batch", "lon", "lat", "direction", "frequency"), np.arange(batch * w * h * d * f, dtype=np.float32).reshape(batch, w, h, d, f)),
            "forcings": (("batch", "lon", "lat", "feature"), np.arange(batch * w * h * 3, dtype=np.float32).reshape(batch, w, h, 3)),
            "bathy": (("batch", "lon", "lat"), np.ones((batch, w, h), dtype=np.float32) * 10.0),
            "mask": (("batch", "lon", "lat", "mask_feature"), np.ones((batch, w, h, 1), dtype=bool)),
        },
        coords={
            "batch": np.arange(batch),
            "lon": np.arange(w),
            "lat": np.arange(h),
            "direction": np.arange(d),
            "frequency": np.arange(f),
            "feature": np.arange(3),
            "mask_feature": np.arange(1),
        },
    )
    data.to_netcdf(path)


def _build_npy_dataset(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    batch = 6
    w = 3
    h = 2
    d = 4
    f = 5
    np.save(path / "wave_spectrum.npy", np.arange(batch * w * h * d * f, dtype=np.float32).reshape(batch, w, h, d, f))
    np.save(path / "forcings.npy", np.arange(batch * w * h * 3, dtype=np.float32).reshape(batch, w, h, 3))
    np.save(path / "bathy.npy", np.ones((batch, w, h), dtype=np.float32) * 10.0)
    np.save(path / "mask.npy", np.ones((batch, w, h, 1), dtype=bool))
    np.save(path / "lon.npy", np.arange(w, dtype=np.float32))
    np.save(path / "lat.npy", np.arange(h, dtype=np.float32))
    np.save(path / "theta.npy", np.arange(d, dtype=np.float32))
    np.save(path / "freq.npy", np.arange(f, dtype=np.float32))


@pytest.mark.consistency
def test_numpy_batch_iterator_shapes():
    loader = NumpyBatchIterator(SimpleArrayDataset(), batch_size=2, shuffle=False)
    batch = next(iter(loader))
    assert batch[0].shape == (2, 1, 2)
    assert batch[0].dtype == np.float32
    assert batch[1].shape == (2, 2)
    assert batch[2].shape == (2, 2)


@pytest.mark.consistency
def test_numpy_batch_iterator_shuffle_determinism():
    loader_a = NumpyBatchIterator(SimpleArrayDataset(), batch_size=2, shuffle=True, seed=42)
    loader_b = NumpyBatchIterator(SimpleArrayDataset(), batch_size=2, shuffle=True, seed=42)
    batches_a = [batch[0][:, 0, 0].tolist() for batch in loader_a]
    batches_b = [batch[0][:, 0, 0].tolist() for batch in loader_b]
    assert batches_a == batches_b


@pytest.mark.consistency
def test_numpy_batch_iterator_num_workers_uses_worker_clones_and_preserves_order():
    dataset = CloneAwareDataset()
    loader = NumpyBatchIterator(dataset, batch_size=1, shuffle=False, num_workers=2)

    batches = list(loader)

    assert dataset.clone_requests == [0, 1]
    values = [int(batch[0][0, 0]) for batch in batches]
    assert values == [0, 1, 2, 3, 4, 5]
    worker_ids = {int(batch[1][0, 0]) for batch in batches}
    assert worker_ids <= {0, 1}


@pytest.mark.consistency
def test_numpy_batch_iterator_uses_subprocess_workers():
    dataset = ProcessAwareDataset()
    loader = NumpyBatchIterator(dataset, batch_size=1, shuffle=False, num_workers=2)

    worker_pids = {int(batch[2][0, 0]) for batch in loader}

    assert worker_pids
    assert os.getpid() not in worker_pids


@pytest.mark.consistency
def test_numpy_batch_iterator_honors_dataset_process_worker_limit():
    dataset = LimitedCloneAwareDataset()
    loader = NumpyBatchIterator(dataset, batch_size=1, shuffle=False, num_workers=4)

    batches = list(loader)

    assert dataset.clone_requests == [0]
    values = [int(batch[0][0, 0]) for batch in batches]
    assert values == [0, 1, 2, 3, 4, 5]
    worker_ids = {int(batch[1][0, 0]) for batch in batches}
    assert worker_ids == {0}


@pytest.mark.consistency
def test_thread_prefetcher_yields_jax_arrays():
    prefetched = ThreadPrefetcher(NumpyBatchIterator(SimpleArrayDataset(), batch_size=2, shuffle=False))
    batch = next(iter(prefetched))
    assert isinstance(batch[0], jax.Array)
    assert isinstance(batch[1], jax.Array)
    assert isinstance(batch[2], np.ndarray)


@pytest.mark.consistency
def test_region_batch_sampler_same_region_per_batch():
    sampler = RegionBatchSampler(DummyRegionDataset(), batch_size=2, drop_last=False, seed=7)
    dataset = DummyRegionDataset()
    for batch_indices in sampler:
        regions = {dataset.samples[index][0] for index in batch_indices}
        assert len(regions) == 1


@pytest.mark.consistency
def test_cached_batch_dataset_no_torch(tmp_path):
    cache_dir = tmp_path / "cache" / "train"
    cache_dir.mkdir(parents=True)
    with open(cache_dir / "meta.json", "w", encoding="utf-8") as file:
        json.dump({"spec_lon": [0, 1], "spec_lat": [0, 1], "num_batches": 1, "has_region": True, "region_names": ["east"], "region_lons": {"east": [0, 1]}, "region_lats": {"east": [0, 1]}}, file)
    np.savez(
        cache_dir / "batch_0.npz",
        spec=np.ones((2, 1, 2, 2, 2, 2), dtype=np.float32),
        forcings=np.ones((2, 1, 2, 2, 3), dtype=np.float32),
        bathy=np.ones((2, 1, 2, 2), dtype=np.float32),
        label=np.ones((2, 1, 2, 2, 2, 2), dtype=np.float32),
        mask=np.ones((2, 1, 2, 2, 1), dtype=bool),
        sparse=np.ones((2, 1, 2, 2, 1), dtype=bool),
        region=np.zeros((2,), dtype=np.int64),
    )
    dataset = CachedBatchDataset(str(cache_dir))
    batch = dataset[0]
    for value in batch[:6]:
        assert isinstance(value, np.ndarray)
    assert isinstance(batch[6], np.ndarray)


@pytest.mark.consistency
def test_loader_factories_source_and_infer_outputs_numpy():
    start_date, end_date = _demo_source_window()
    train_loader, val_loader = create_train_val_dataloaders_from_source(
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
    _assert_numpy_training_batch(next(iter(train_loader)))
    _assert_numpy_training_batch(next(iter(val_loader)))

    infer_loader = create_infer_dataloader(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        sample_indices=[0],
        time_index=_load_demo_time_index(),
        lead_time=2,
        batch_size=1,
        num_workers=0,
    )
    _assert_numpy_training_batch(next(iter(infer_loader)))

    train_loader.dataset.close()
    val_loader.dataset.close()
    infer_loader.dataset.close()


@pytest.mark.consistency
@pytest.mark.parametrize("num_workers", [2, 4])
def test_source_loader_supports_subprocess_workers(num_workers):
    start_date, end_date = _demo_source_window()
    train_loader, val_loader = create_train_val_dataloaders_from_source(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=2,
        batch_size=1,
        train_split_ratio=0.8,
        num_workers=num_workers,
        seed=42,
    )

    _assert_numpy_training_batch(next(iter(train_loader)))
    _assert_numpy_training_batch(next(iter(val_loader)))

    train_loader.dataset.close()
    val_loader.dataset.close()


@pytest.mark.consistency
def test_source_dataset_worker_pickle_reuses_alignment(monkeypatch):
    import dataset_source_jax as dataset_module

    start_date, _ = _demo_source_window()
    time_index = _load_demo_time_index()
    align_calls = []
    original_align = dataset_module.WaveSequenceDataset._align_spatial_grids

    def wrapped_align(self):
        align_calls.append(1)
        return original_align(self)

    monkeypatch.setattr(dataset_module.WaveSequenceDataset, "_align_spatial_grids", wrapped_align)

    dataset = dataset_module.WaveSequenceDataset(
        spectrum_root_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc_path=str(DEMO_WAVE_NC),
        wind_nc_path=str(DEMO_WIND_NC),
        indices=np.arange(2, dtype=np.int64),
        time_index=time_index,
        lead_time=2,
    )

    worker_clone = dataset.clone_for_worker(0)
    restored = pickle.loads(pickle.dumps(worker_clone))

    assert len(align_calls) == 1
    assert restored.spec_mode == dataset.spec_mode
    assert restored.s_lon_slice.start == dataset.s_lon_slice.start
    assert restored.s_lon_slice.stop == dataset.s_lon_slice.stop

    dataset.close()
    restored.close()


@pytest.mark.consistency
def test_multisource_factory_outputs_numpy_and_region_consistent():
    start_date, end_date = _demo_source_window()
    train_loader, _val_loader = create_train_val_dataloaders_from_multisource(
        spectrum_dirs={"east": str(DEMO_SPECTRUM_DIR), "west": str(DEMO_SPECTRUM_DIR)},
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=2,
        batch_size=1,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
        region_batch_sizes={"east": 1, "west": 1},
    )
    batch = next(iter(train_loader))
    _assert_numpy_training_batch(batch, expect_region=True)
    assert len(np.unique(batch[6])) == 1

    for dataset in train_loader.dataset.datasets.values():
        dataset.close()


@pytest.mark.consistency
def test_processed_and_npy_factories_output_numpy(tmp_path):
    processed_nc = tmp_path / "processed.nc"
    npy_dir = tmp_path / "npy"
    _build_processed_nc(processed_nc)
    _build_npy_dataset(npy_dir)

    train_loader_nc, _ = create_dataloaders(
        processed_data_path=str(processed_nc),
        lead_time=2,
        batch_size=2,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )
    train_loader_npy, _ = create_npy_dataloaders(
        processed_data_path=str(npy_dir),
        lead_time=2,
        batch_size=2,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )

    for loader in (train_loader_nc, train_loader_npy):
        batch = next(iter(loader))
        assert len(batch) == 6
        for value in batch:
            assert isinstance(value, np.ndarray)


@pytest.mark.consistency
def test_maybe_prepare_cache_returns_numpy_cached_loader(tmp_path):
    start_date, end_date = _demo_source_window()
    train_loader, val_loader = create_train_val_dataloaders_from_source(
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

    args = SimpleNamespace(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=start_date,
        end_date=end_date,
        lead_time=2,
        batch_size=1,
        cache_root=str(tmp_path / "cache_root"),
        region_batch_sizes=None,
    )

    cached_train_loader, cached_val_loader, cached_ds = maybe_prepare_cache(args, train_loader, val_loader)
    assert isinstance(cached_ds, CachedBatchDataset)
    for loader in (cached_train_loader, cached_val_loader):
        batch = next(iter(loader))
        assert len(batch) in {7, 8}
        for value in batch[:6]:
            assert isinstance(value, np.ndarray)

    train_loader.dataset.ds_wave.close()
    train_loader.dataset.ds_wind.close()
    val_loader.dataset.ds_wave.close()
    val_loader.dataset.ds_wind.close()


def test_dataloader_source_jax_no_torch_import(monkeypatch):
    module_path = Path(PROJECT_ROOT) / "dataloader_source_jax.py"
    source = module_path.read_text(encoding="utf-8")
    assert "import torch" not in source
    assert "from torch.utils.data" not in source

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("dataloader_source_jax.py must not import torch")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    spec = importlib.util.spec_from_file_location("dataloader_source_jax_isolated", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "NumpyBatchIterator")