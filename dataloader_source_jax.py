# -*- coding: utf-8 -*-
from __future__ import annotations

import glob
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import threading
import traceback
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import xarray as xr

from dataset_source_jax import (
    MultiRegionWaveSequenceDataset,
    WaveInferDataset,
    WaveSequenceDataset,
    _load_altimetry_targets,
    _prepare_altimetry_dataset,
)
from utils.logger import create_logger


logger = create_logger()


def _clone_dataset_for_worker(dataset, worker_id: int):
    if hasattr(dataset, "clone_for_worker"):
        return dataset.clone_for_worker(worker_id)
    return dataset


def _close_dataset(dataset) -> None:
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


def _close_loader_dataset(loader) -> None:
    dataset = getattr(loader, "dataset", None)
    if dataset is not None:
        _close_dataset(dataset)


def _max_process_workers(dataset) -> int | None:
    max_workers = getattr(dataset, "max_process_workers", None)
    if callable(max_workers):
        max_workers = max_workers()
    if max_workers is None:
        return None
    return max(0, int(max_workers))


def _is_pickleable(value) -> bool:
    try:
        pickle.dumps(value)
    except Exception:
        return False
    return True


def _process_worker_loop(worker_dataset, batch_size, collate_fn, task_queue, result_queue):
    # Each worker owns its dataset instance and only returns host-serializable batches.
    try:
        while True:
            task = task_queue.get()
            if task is None:
                return
            batch_pos, batch_indices = task
            items = [worker_dataset[int(index)] for index in batch_indices]
            batch = items[0] if batch_size is None else collate_fn(items)
            result_queue.put((batch_pos, batch, None))
    except BaseException as exc:
        result_queue.put(
            (
                None,
                None,
                {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
        )
    finally:
        _close_dataset(worker_dataset)


def _tensor_like_to_numpy(value):
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return np.asarray(value)
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    return value


def _host_array(value):
    value = _tensor_like_to_numpy(value)
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        return np.asarray(value)
    if isinstance(value, (list, tuple)):
        return np.asarray(value)
    return value


def _numpy_collate(items):
    batch = []
    for values in zip(*items):
        first = _tensor_like_to_numpy(values[0])
        if first is None:
            batch.append(None)
            continue
        if isinstance(first, np.ndarray):
            arrays = [_tensor_like_to_numpy(value) for value in values]
            batch.append(np.stack(arrays, axis=0))
            continue
        if isinstance(first, np.generic):
            batch.append(np.asarray(values))
            continue
        if isinstance(first, (bool, int, float, np.bool_, np.integer, np.floating)):
            batch.append(np.asarray(values))
            continue
        if isinstance(first, str):
            batch.append(np.asarray(values))
            continue
        if isinstance(first, (list, tuple)):
            batch.append(np.asarray(values))
            continue
        batch.append(np.asarray([_host_array(value) for value in values], dtype=object))
    return tuple(batch)


def _device_put_batch(batch):
    if isinstance(batch, np.ndarray):
        if batch.dtype.kind not in "biufc":
            return batch
        return jax.device_put(batch)
    if isinstance(batch, np.generic):
        return jax.device_put(np.asarray(batch))
    if isinstance(batch, tuple):
        return tuple(_device_put_batch(value) for value in batch)
    if isinstance(batch, list):
        return [_device_put_batch(value) for value in batch]
    if isinstance(batch, dict):
        return {key: _device_put_batch(value) for key, value in batch.items()}
    return batch


class NumpyBatchIterator:
    """Pure NumPy batch iterator compatible with current loader call sites."""

    def __init__(
        self,
        dataset,
        batch_size: int | None = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
        batch_sampler=None,
        num_workers: int = 0,
        collate_fn=None,
    ):
        if batch_sampler is None and batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be positive when provided")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.batch_sampler = batch_sampler
        self.num_workers = int(num_workers)
        self.collate_fn = collate_fn or _numpy_collate
        self._iteration = 0
        self._warned_worker_cap = False

    def __len__(self):
        if self.batch_sampler is not None:
            return len(self.batch_sampler)
        if self.batch_size is None:
            return len(self.dataset)
        total = len(self.dataset)
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size

    def _shuffled_indices(self):
        indices = np.arange(len(self.dataset), dtype=np.int64)
        if not self.shuffle:
            return indices
        if self.seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.seed + self._iteration)
        return rng.permutation(indices)

    def _batch_plan(self):
        if self.batch_sampler is not None:
            return [list(batch_indices) for batch_indices in self.batch_sampler]

        indices = self._shuffled_indices()
        if self.batch_size is None:
            return [[int(index)] for index in indices]

        batches = []
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            if len(batch_indices) < self.batch_size and self.drop_last:
                continue
            batches.append(batch_indices.tolist())
        return batches

    def _serial_iter(self, batch_plan):
        for batch_indices in batch_plan:
            if self.batch_size is None:
                yield self.dataset[int(batch_indices[0])]
                continue
            items = [self.dataset[int(index)] for index in batch_indices]
            yield self.collate_fn(items)

    def _parallel_iter(self, batch_plan):
        worker_count = min(self.num_workers, len(batch_plan))
        dataset_max_workers = _max_process_workers(self.dataset)
        if dataset_max_workers is not None:
            worker_count = min(worker_count, dataset_max_workers)
            if self.num_workers > worker_count and not self._warned_worker_cap:
                logger.warning(
                    "Requested num_workers=%s but dataset %s limits process workers to %s; using safe fallback.",
                    self.num_workers,
                    type(self.dataset).__name__,
                    worker_count,
                )
                self._warned_worker_cap = True
        if worker_count <= 0:
            yield from self._serial_iter(batch_plan)
            return

        if not _is_pickleable(self.collate_fn):
            logger.warning(
                "Collate function %r is not pickleable; falling back to serial iteration.",
                self.collate_fn,
            )
            yield from self._serial_iter(batch_plan)
            return

        ctx = mp.get_context("spawn")
        task_queue = ctx.SimpleQueue()
        result_queue = ctx.SimpleQueue()
        workers = []

        try:
            for worker_id in range(worker_count):
                worker_dataset = _clone_dataset_for_worker(self.dataset, worker_id)
                worker = ctx.Process(
                    target=_process_worker_loop,
                    args=(worker_dataset, self.batch_size, self.collate_fn, task_queue, result_queue),
                    daemon=True,
                )
                worker.start()
                workers.append(worker)
                if worker_dataset is not self.dataset:
                    _close_dataset(worker_dataset)

            for batch_pos, batch_indices in enumerate(batch_plan):
                task_queue.put((batch_pos, batch_indices))
            for _ in range(worker_count):
                task_queue.put(None)

            pending = {}
            next_batch_pos = 0
            completed = 0
            total_batches = len(batch_plan)
            while completed < total_batches:
                batch_pos, batch, error = result_queue.get()
                if error is not None:
                    raise RuntimeError(
                        "Worker process failed with {type}: {message}\n{traceback}".format(**error)
                    )
                pending[batch_pos] = batch
                # Workers may finish out of order; yield in the original batch order.
                while next_batch_pos in pending:
                    yield pending.pop(next_batch_pos)
                    next_batch_pos += 1
                    completed += 1
        finally:
            for _ in workers:
                try:
                    task_queue.put(None)
                except Exception:
                    break

            for worker in workers:
                worker.join(timeout=1)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=1)

            try:
                task_queue.close()
            except Exception:
                pass
            try:
                result_queue.close()
            except Exception:
                pass

    def __iter__(self):
        self._iteration += 1
        batch_plan = self._batch_plan()
        if not batch_plan:
            return

        if self.num_workers <= 0 or len(batch_plan) == 1:
            yield from self._serial_iter(batch_plan)
            return

        yield from self._parallel_iter(batch_plan)


class NpyWaveSequenceDataset:
    """Pure NumPy memmap dataset matching the legacy .npy training contract."""

    def __init__(self, npy_data_dir, indices, lead_time):
        self.npy_data_dir = npy_data_dir
        self.indices = indices
        self.lead_time = lead_time
        self.spec_data = np.load(os.path.join(npy_data_dir, "wave_spectrum.npy"), mmap_mode="r")
        self.forcings_data = np.load(os.path.join(npy_data_dir, "forcings.npy"), mmap_mode="r")
        self.bathy_data = np.load(os.path.join(npy_data_dir, "bathy.npy"), mmap_mode="r")
        self.mask_data = np.load(os.path.join(npy_data_dir, "mask.npy"), mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start_idx = self.indices[idx]
        spec_input = np.expand_dims(np.asarray(self.spec_data[start_idx], dtype=np.float32), axis=0)
        forcings = np.asarray(self.forcings_data[start_idx : start_idx + self.lead_time], dtype=np.float32)
        bathy = np.asarray(self.bathy_data[start_idx : start_idx + self.lead_time], dtype=np.float32)
        spec_label = np.asarray(self.spec_data[start_idx + 1 : start_idx + 1 + self.lead_time], dtype=np.float32)
        mask = np.expand_dims(np.asarray(self.mask_data[start_idx], dtype=bool), axis=0)
        sparse_mask = mask.copy()
        return spec_input, forcings, bathy, spec_label, mask, sparse_mask


class ProcessedNetCDFWaveSequenceDataset:
    """Pure NumPy dataset for legacy processed NetCDF inputs."""

    def __init__(
        self,
        processed_data_path,
        indices,
        lead_time,
        rescale_forcings=True,
        norm_stats_path="./data/data_validate_norm_stats.json",
        sparse_mask_path=None,
    ):
        self.processed_data_path = processed_data_path
        self.indices = indices
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path
        self.norm_factors = None
        if not rescale_forcings:
            try:
                with open(norm_stats_path, "r", encoding="utf-8") as file:
                    self.norm_factors = json.load(file)
            except (FileNotFoundError, json.JSONDecodeError):
                self.norm_factors = None

    def _denormalize_forcings(self, forcings):
        if self.norm_factors is None:
            return forcings
        forcings_denorm = forcings.copy()
        forcings_denorm[:, :, :, 0] = (forcings[:, :, :, 0] - self.norm_factors["spectrum"]["norm_mean"]) / self.norm_factors["spectrum"]["norm_std"] * self.norm_factors["bathymetry"]["norm_std"] + self.norm_factors["bathymetry"]["norm_mean"]
        forcings_denorm[:, :, :, 1] = (forcings[:, :, :, 1] - self.norm_factors["spectrum"]["norm_mean"]) / self.norm_factors["spectrum"]["norm_std"] * self.norm_factors["u_wind"]["norm_std"] + self.norm_factors["u_wind"]["norm_mean"]
        forcings_denorm[:, :, :, 2] = (forcings[:, :, :, 2] - self.norm_factors["spectrum"]["norm_mean"]) / self.norm_factors["spectrum"]["norm_std"] * self.norm_factors["v_wind"]["norm_std"] + self.norm_factors["v_wind"]["norm_mean"]
        return forcings_denorm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start_idx = self.indices[idx]
        with xr.open_dataset(self.processed_data_path) as ds:
            spec_input = ds["wave_spectrum"].isel(batch=start_idx).values
            forcings = ds["forcings"].isel(batch=slice(start_idx, start_idx + self.lead_time)).values
            bathy = ds["bathy"].isel(batch=slice(start_idx, start_idx + self.lead_time)).values
            spec_label = ds["wave_spectrum"].isel(batch=slice(start_idx + 1, start_idx + 1 + self.lead_time)).values
            mask = ds["mask"].isel(batch=start_idx).values

        if self.sparse_mask_path is not None:
            with xr.open_dataset(self.sparse_mask_path) as sparse_ds:
                sparse_mask = sparse_ds["sparse_mask"].isel(batch=start_idx).values
        else:
            sparse_mask = mask.copy()

        if not self.rescale_forcings:
            forcings = self._denormalize_forcings(forcings)

        spec_input = np.expand_dims(np.asarray(spec_input, dtype=np.float32), axis=0)
        forcings = np.asarray(forcings, dtype=np.float32)
        bathy = np.asarray(bathy, dtype=np.float32)
        spec_label = np.asarray(spec_label, dtype=np.float32)
        mask = np.expand_dims(np.asarray(mask, dtype=bool), axis=0)
        sparse_mask = np.expand_dims(np.asarray(sparse_mask, dtype=bool), axis=0)
        return spec_input, forcings, bathy, spec_label, mask, sparse_mask


class ThreadPrefetcher:
    """Background thread prefetcher that prepares batches off the consumer thread."""

    _SENTINEL = object()

    def __init__(self, source, buffer_size: int = 2, transform=None):
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        self._source = source
        self._buffer_size = int(buffer_size)
        self._transform = transform or _device_put_batch
        self._queue: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._error: BaseException | None = None

    def __len__(self):
        return len(self._source) if hasattr(self._source, "__len__") else 0

    def __iter__(self):
        self.close()
        self._stop.clear()
        self._error = None
        self._queue = queue.Queue(maxsize=self._buffer_size)
        self._thread = threading.Thread(target=self._producer, daemon=True, name="Prefetch")
        self._thread.start()
        try:
            while True:
                item = self._queue.get()
                if item is self._SENTINEL:
                    if self._error is not None:
                        raise self._error
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self.close()

    def close(self) -> None:
        self._stop.set()

        if self._queue is not None:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)

        self._thread = None
        self._queue = None

    @property
    def error(self) -> BaseException | None:
        return self._error

    def _put_with_stop(self, item) -> bool:
        if self._queue is None:
            return False
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _producer(self) -> None:
        try:
            for batch in self._source:
                if self._stop.is_set():
                    break
                prepared = self._transform(batch)
                if not self._put_with_stop(prepared):
                    return
        except BaseException as exc:
            self._error = exc
            self._put_with_stop(exc)
        finally:
            self._put_with_stop(self._SENTINEL)


class CachedBatchDataset:
    """Dataset wrapper for cached spectrum/forcing batches.

    Optional altimetry is attached at read time and never persisted in the
    expensive source cache.
    """

    def __init__(self, cache_dir: str, altimetry_nc_path: str | None = None):
        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing cache metadata at {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as file:
            meta = json.load(file)
        self.spec_lon = np.array(meta.get("spec_lon", []), dtype=np.float32)
        self.spec_lat = np.array(meta.get("spec_lat", []), dtype=np.float32)
        self.region_lon_map = {key: np.array(value, dtype=np.float32) for key, value in meta.get("region_lons", {}).items()}
        self.region_lat_map = {key: np.array(value, dtype=np.float32) for key, value in meta.get("region_lats", {}).items()}
        self.num_batches = int(meta.get("num_batches", 0))
        self.has_region = bool(meta.get("has_region", False))
        self.region_names = meta.get("region_names", []) if self.has_region else []
        self.altimetry_nc_path = altimetry_nc_path
        self.ds_altimetry = None

        self.batch_files = sorted(glob.glob(os.path.join(cache_dir, "batch_*.npz")))
        if len(self.batch_files) != self.num_batches:
            raise RuntimeError("Cached batch files count mismatch or incomplete")

    def __len__(self):
        return self.num_batches

    def __getitem__(self, idx):
        data = np.load(self.batch_files[idx])
        spec_b = np.asarray(data["spec"], dtype=np.float32)
        forc_b = np.asarray(data["forcings"], dtype=np.float32)
        bathy_b = np.asarray(data["bathy"], dtype=np.float32)
        label_b = np.asarray(data["label"], dtype=np.float32)
        mask_b = np.asarray(data["mask"], dtype=bool)
        sparse_b = np.asarray(data["sparse"], dtype=bool)
        time_b = np.asarray(data["time_info"]) if "time_info" in data else None
        region_b = np.asarray(data["region"], dtype=np.int64) if self.has_region and "region" in data else None
        result = (spec_b, forc_b, bathy_b, label_b, mask_b, sparse_b)
        if self.has_region:
            return result + (region_b, time_b)
        result += (time_b,)
        if self.altimetry_nc_path:
            if self.ds_altimetry is None:
                opened = xr.open_dataset(self.altimetry_nc_path)
                target_is_360 = bool(self.spec_lon.size and np.nanmax(self.spec_lon) > 180.0)
                self.ds_altimetry = _prepare_altimetry_dataset(opened, target_is_360)
            batch_times = np.asarray(time_b)
            flat_times = pd.DatetimeIndex(batch_times.reshape(-1))
            altimetry_b, altimetry_mask_b = _load_altimetry_targets(
                self.ds_altimetry,
                flat_times,
                self.spec_lon,
                self.spec_lat,
            )
            altimetry_shape = (*batch_times.shape, len(self.spec_lon), len(self.spec_lat))
            result += (
                altimetry_b.reshape(altimetry_shape),
                altimetry_mask_b.reshape(altimetry_shape),
            )
        return result

    def close(self):
        if self.ds_altimetry is not None:
            self.ds_altimetry.close()
            self.ds_altimetry = None

    def clone_for_worker(self, worker_id=0):
        clone = type(self).__new__(type(self))
        clone.__dict__.update(self.__dict__)
        clone.ds_altimetry = None
        return clone

    def max_process_workers(self):
        return None


class RegionBatchSampler:
    """Yield batches where all samples come from the same region."""

    def __init__(
        self,
        dataset,
        batch_size: int,
        drop_last: bool,
        seed: int | None = None,
        region_batch_sizes: dict[str, int] | None = None,
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.default_batch_size = int(batch_size)
        self.drop_last = drop_last
        self.seed = seed
        self._iteration = 0

        region_names = list(dataset.region_names)
        self.region_batch_sizes: dict[str, int] = {}
        if region_batch_sizes:
            if not isinstance(region_batch_sizes, dict):
                raise ValueError("region_batch_sizes must be a dict of region -> batch_size")
            unknown = set(region_batch_sizes.keys()) - set(region_names)
            if unknown:
                raise ValueError(f"region_batch_sizes contains unknown regions: {unknown}")
            for region_name, local_batch_size in region_batch_sizes.items():
                if not isinstance(local_batch_size, (int, float)) or int(local_batch_size) <= 0:
                    raise ValueError("batch sizes must be positive")
                self.region_batch_sizes[region_name] = int(local_batch_size)

        region_to_indices = {name: [] for name in region_names}
        for global_idx, (region_name, _local_idx) in enumerate(dataset.samples):
            region_to_indices[region_name].append(global_idx)
        self.region_to_indices = region_to_indices

    def _batch_size_for(self, region_name: str) -> int:
        return self.region_batch_sizes.get(region_name, self.default_batch_size)

    def _rng(self):
        if self.seed is None:
            return np.random.default_rng()
        return np.random.default_rng(self.seed + self._iteration)

    def __iter__(self):
        self._iteration += 1
        rng = self._rng()
        region_batches = []
        for region_name, indices in self.region_to_indices.items():
            if not indices:
                continue
            local_batch_size = self._batch_size_for(region_name)
            permuted = rng.permutation(np.asarray(indices, dtype=np.int64))
            for start in range(0, len(permuted), local_batch_size):
                batch = permuted[start : start + local_batch_size].tolist()
                if len(batch) < local_batch_size and self.drop_last:
                    continue
                region_batches.append(batch)
        if not region_batches:
            return
        for batch_idx in rng.permutation(len(region_batches)).tolist():
            yield region_batches[batch_idx]

    def __len__(self):
        total = 0
        for region_name, indices in self.region_to_indices.items():
            local_batch_size = self._batch_size_for(region_name)
            if self.drop_last:
                total += len(indices) // local_batch_size
            else:
                total += (len(indices) + local_batch_size - 1) // local_batch_size
        return total


def create_raw_dataloaders(
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    lead_time,
    batch_size,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
):
    time_index = pd.date_range(start=start_date, end=end_date, freq="h")
    total_samples = len(time_index) - lead_time
    indices = np.arange(total_samples, dtype=np.int64)
    split = int(len(indices) * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]

    train_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
    )
    val_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
    )

    train_loader = NumpyBatchIterator(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = NumpyBatchIterator(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def create_dataloaders(
    processed_data_path,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=True,
    norm_stats_path="./data/data_validate_norm_stats.json",
    sparse_mask_path=None,
    seed: int | None = None,
):
    logger.info("Creating JAX-compatible loaders with Lazy Loading")
    with xr.open_dataset(processed_data_path) as ds:
        total_samples = ds.sizes["batch"]
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]

    train_dataset = ProcessedNetCDFWaveSequenceDataset(
        processed_data_path,
        train_indices,
        lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )
    val_dataset = ProcessedNetCDFWaveSequenceDataset(
        processed_data_path,
        val_indices,
        lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )

    train_loader = NumpyBatchIterator(train_dataset, batch_size=batch_size, shuffle=True, seed=seed, num_workers=num_workers)
    val_loader = NumpyBatchIterator(val_dataset, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers)
    logger.info("JAX-compatible loaders created successfully")
    return train_loader, val_loader


def create_npy_dataloaders(
    processed_data_path,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    seed: int | None = None,
):
    logger.info("Creating JAX-compatible loaders with Memory-Mapped (.npy) Dataset")
    spec_shape = np.load(os.path.join(processed_data_path, "wave_spectrum.npy"), mmap_mode="r").shape
    total_samples = spec_shape[0]
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]

    train_dataset = NpyWaveSequenceDataset(processed_data_path, train_indices, lead_time)
    val_dataset = NpyWaveSequenceDataset(processed_data_path, val_indices, lead_time)

    train_loader = NumpyBatchIterator(train_dataset, batch_size=batch_size, shuffle=True, seed=seed, num_workers=num_workers)
    val_loader = NumpyBatchIterator(val_dataset, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers)
    logger.info("JAX-compatible loaders created successfully")
    return train_loader, val_loader


def create_train_val_dataloaders_from_source(
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
    seed: int | None = None,
    sample_interval: int = 1,
    lon=None,
    lat=None,
    altimetry_nc_path=None,
):
    time_index = pd.date_range(start=start_date, end=end_date, freq="h")
    total_samples = len(time_index) - lead_time
    if total_samples <= 0:
        raise ValueError("time range too short for given lead_time")
    if sample_interval <= 0:
        raise ValueError("sample_interval must be a positive integer")

    all_indices = np.arange(0, total_samples, sample_interval, dtype=np.int64)
    logger.info(
        "Sample interval=%s: %s hourly slots -> %s sampled slots",
        sample_interval,
        total_samples,
        len(all_indices),
    )
    split_idx = int(len(all_indices) * train_split_ratio)
    train_idx = all_indices[:split_idx]
    val_idx = all_indices[split_idx:]

    train_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        lon=lon,
        lat=lat,
        altimetry_nc_path=altimetry_nc_path,
    )
    val_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        lon=lon,
        lat=lat,
        altimetry_nc_path=altimetry_nc_path,
    )

    train_loader = NumpyBatchIterator(train_ds, batch_size=batch_size, shuffle=True, seed=seed, num_workers=num_workers)
    val_loader = NumpyBatchIterator(val_ds, batch_size=batch_size, shuffle=False, seed=seed, num_workers=num_workers)
    return train_loader, val_loader


def create_train_val_dataloaders_from_multisource(
    spectrum_dirs: dict,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
    seed: int | None = None,
    region_order: list[str] | None = None,
    region_batch_sizes: dict[str, int] | None = None,
    sample_interval: int = 1,
):
    if not isinstance(spectrum_dirs, dict) or not spectrum_dirs:
        raise ValueError("spectrum_dirs must be a non-empty dict: region -> spectrum_root_dir")

    time_index = pd.date_range(start=start_date, end=end_date, freq="h")
    total_samples = len(time_index) - lead_time
    if total_samples <= 0:
        raise ValueError("time range too short for given lead_time")
    if sample_interval <= 0:
        raise ValueError("sample_interval must be a positive integer")

    all_indices = np.arange(0, total_samples, sample_interval, dtype=np.int64)
    logger.info(
        "Sample interval=%s: %s hourly slots -> %s sampled slots",
        sample_interval,
        total_samples,
        len(all_indices),
    )
    split_idx = int(len(all_indices) * train_split_ratio)
    train_idx = all_indices[:split_idx]
    val_idx = all_indices[split_idx:]

    train_ds = MultiRegionWaveSequenceDataset(
        spectrum_root_dirs=spectrum_dirs,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        region_order=region_order,
    )
    val_ds = MultiRegionWaveSequenceDataset(
        spectrum_root_dirs=spectrum_dirs,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        region_order=region_order,
    )

    if region_batch_sizes is not None:
        if not isinstance(region_batch_sizes, dict) or not region_batch_sizes:
            raise ValueError("region_batch_sizes must be a non-empty dict when provided")
        unknown_regions = set(region_batch_sizes.keys()) - set(train_ds.region_names)
        if unknown_regions:
            raise ValueError(f"region_batch_sizes contains unknown regions: {unknown_regions}")
        for region_name, local_batch_size in region_batch_sizes.items():
            if not isinstance(local_batch_size, (int, float)) or int(local_batch_size) <= 0:
                raise ValueError("region_batch_sizes values must be positive integers")
            region_batch_sizes[region_name] = int(local_batch_size)

    train_sampler = RegionBatchSampler(train_ds, batch_size=batch_size, drop_last=False, seed=seed, region_batch_sizes=region_batch_sizes)
    val_sampler = RegionBatchSampler(val_ds, batch_size=batch_size, drop_last=False, seed=seed, region_batch_sizes=region_batch_sizes)

    train_loader = NumpyBatchIterator(train_ds, batch_sampler=train_sampler, num_workers=num_workers)
    val_loader = NumpyBatchIterator(val_ds, batch_sampler=val_sampler, num_workers=num_workers)
    return train_loader, val_loader


def _resolve_cache_root(cache_root: str | None) -> str:
    if cache_root:
        return os.path.abspath(cache_root)
    script_dir = Path(__file__).resolve().parent
    return str((script_dir.parent / "cache_from_source").resolve())


def _cache_signature(args) -> str:
    spectrum_part = getattr(args, "spectrum_dir", None)
    if spectrum_part is None and hasattr(args, "spectrum_dirs"):
        spectrum_part = {key: args.spectrum_dirs[key] for key in sorted(args.spectrum_dirs.keys())}

    cache_spec = {
        "cache_version": 2,
        "spectrum": spectrum_part,
        "wave_nc": getattr(args, "wave_nc", None),
        "wind_nc": getattr(args, "wind_nc", None),
        "start_date": getattr(args, "start_date", None),
        "end_date": getattr(args, "end_date", None),
        "lead_time": getattr(args, "lead_time", None),
        "sample_interval": getattr(args, "sample_interval", 1),
        "batch_size": getattr(args, "batch_size", None),
        "train_split_ratio": getattr(args, "train_split_ratio", None),
        "seed": getattr(args, "seed", None),
        "rescale_forcings": getattr(args, "rescale_forcings", None),
        "norm_stats_path": getattr(args, "norm_stats_path", None),
        "sparse_mask_path": getattr(args, "sparse_mask_path", None),
        "region_order": getattr(args, "region_order", None),
        "region_batch_sizes": getattr(args, "region_batch_sizes", None),
    }
    lon = getattr(args, "lon", None)
    lat = getattr(args, "lat", None)
    if lon is not None or lat is not None:
        cache_spec.update(
            {
                "cache_version": 3,
                "lon": lon,
                "lat": lat,
            }
        )
    return json.dumps(cache_spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


def _make_cache_dir(args) -> str:
    key_hash = hashlib.md5(_cache_signature(args).encode("utf-8")).hexdigest()[:10]
    base_root = _resolve_cache_root(getattr(args, "cache_root", None))
    return os.path.join(base_root, key_hash)


def _write_cache_batchwise(split_name: str, loader, cache_root: str) -> int:
    split_dir = os.path.join(cache_root, split_name)
    os.makedirs(split_dir, exist_ok=True)
    count = 0
    for batch_idx, batch in enumerate(loader):
        if len(batch) == 7:
            spec_b, forc_b, bathy_b, spec_label_b, mask_b, sparse_b, time_b = batch
            region_b = None
        elif len(batch) == 9:
            spec_b, forc_b, bathy_b, spec_label_b, mask_b, sparse_b, time_b, _altimetry_b, _altimetry_mask_b = batch
            region_b = None
        else:
            spec_b, forc_b, bathy_b, spec_label_b, mask_b, sparse_b, region_b, time_b = batch
        save_kwargs = {
            "spec": np.asarray(_host_array(spec_b)),
            "forcings": np.asarray(_host_array(forc_b)),
            "bathy": np.asarray(_host_array(bathy_b)),
            "label": np.asarray(_host_array(spec_label_b)),
            "mask": np.asarray(_host_array(mask_b)),
            "sparse": np.asarray(_host_array(sparse_b)),
        }
        if time_b is not None:
            save_kwargs["time_info"] = np.asarray(_host_array(time_b))
        if region_b is not None:
            save_kwargs["region"] = np.asarray(_host_array(region_b), dtype=np.int64)
        np.savez(os.path.join(split_dir, f"batch_{batch_idx}.npz"), **save_kwargs)
        count += 1
    return count


def maybe_prepare_cache(args, train_loader, val_loader):
    cache_root = _make_cache_dir(args)
    train_meta = os.path.join(cache_root, "train", "meta.json")
    val_meta = os.path.join(cache_root, "val", "meta.json")

    def build_meta(ds_obj, split_dir, num_batches: int):
        has_region = hasattr(ds_obj, "region_names")
        region_lons = {}
        region_lats = {}
        if has_region:
            region_lons = {name: np.asarray(getattr(ds_obj, "region_lon_map", {}).get(name, []), dtype=float).tolist() for name in getattr(ds_obj, "region_names", [])}
            region_lats = {name: np.asarray(getattr(ds_obj, "region_lat_map", {}).get(name, []), dtype=float).tolist() for name in getattr(ds_obj, "region_names", [])}
        meta = {
            "cache_signature": _cache_signature(args),
            "spec_lon": np.asarray(getattr(ds_obj, "spec_lon", []), dtype=float).tolist(),
            "spec_lat": np.asarray(getattr(ds_obj, "spec_lat", []), dtype=float).tolist(),
            "num_batches": num_batches,
            "has_region": has_region,
            "region_names": getattr(ds_obj, "region_names", []) if has_region else [],
            "region_lons": region_lons,
            "region_lats": region_lats,
        }
        with open(os.path.join(split_dir, "meta.json"), "w", encoding="utf-8") as file:
            json.dump(meta, file)

    def load_cached_loaders():
        altimetry_nc_path = getattr(args, "altimetry_nc", None)
        train_ds = CachedBatchDataset(os.path.join(cache_root, "train"), altimetry_nc_path=altimetry_nc_path)
        val_ds = CachedBatchDataset(os.path.join(cache_root, "val"), altimetry_nc_path=altimetry_nc_path)
        train_loader_cached = NumpyBatchIterator(
            train_ds,
            batch_size=None,
            shuffle=True,
            seed=getattr(train_loader, "seed", None),
            num_workers=getattr(train_loader, "num_workers", 0),
        )
        val_loader_cached = NumpyBatchIterator(
            val_ds,
            batch_size=None,
            shuffle=False,
            seed=getattr(val_loader, "seed", None),
            num_workers=getattr(val_loader, "num_workers", 0),
        )
        return train_loader_cached, val_loader_cached, train_ds

    if os.path.exists(train_meta) and os.path.exists(val_meta):
        logger.info("Using cached source batches from %s", cache_root)
        cached_loaders = load_cached_loaders()
        _close_loader_dataset(train_loader)
        _close_loader_dataset(val_loader)
        return cached_loaders

    os.makedirs(cache_root, exist_ok=True)
    logger.info("Building source-data cache at %s", cache_root)
    train_batches = _write_cache_batchwise("train", train_loader, cache_root)
    val_batches = _write_cache_batchwise("val", val_loader, cache_root)
    build_meta(train_loader.dataset, os.path.join(cache_root, "train"), train_batches)
    build_meta(val_loader.dataset, os.path.join(cache_root, "val"), val_batches)
    logger.info(
        "Finished source-data cache build: train_batches=%s, val_batches=%s",
        train_batches,
        val_batches,
    )
    cached_loaders = load_cached_loaders()
    _close_loader_dataset(train_loader)
    _close_loader_dataset(val_loader)
    return cached_loaders


def create_infer_dataloader(
    spectrum_dir,
    wave_nc,
    wind_nc,
    sample_indices,
    time_index,
    lead_time,
    batch_size,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
    lon=None,
    lat=None,
    altimetry_nc_path=None,
):
    ds = WaveInferDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=sample_indices,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
        lon=lon,
        lat=lat,
        altimetry_nc_path=altimetry_nc_path,
    )
    return NumpyBatchIterator(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
