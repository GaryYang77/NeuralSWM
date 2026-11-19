"""Prepare the next ERA5 time window while inference uses the current one."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import logging
from multiprocessing import get_context
import threading

import numpy as np
import pandas as pd
import xarray as xr


logger = logging.getLogger(__name__)


def era5_time_chunk(field, time_dim):
    chunks = field.encoding.get("chunksizes")
    return chunks[field.get_axis_num(time_dim)] if chunks else 1


def era5_window_bounds(position, time_chunk, block_size):
    """Return the half-open read window containing position within its physical chunk."""
    chunk_start = position // time_chunk * time_chunk
    start = chunk_start + (position - chunk_start) // block_size * block_size
    return start, min(start + block_size, chunk_start + time_chunk)


def load_era5_window(field, time_dim, bounds, spatial, stride):
    window = field.isel({time_dim: slice(*bounds)}).sel(spatial)
    values = window.transpose(time_dim, ...).values[:, ::stride, ::stride]
    return values.copy() if stride > 1 else values


@dataclass(frozen=True)
class Era5FieldSource:
    path: str
    name: str
    spatial: dict[str, slice]
    stride: int = 1


def _read_era5_window(source, time_dim, bounds):
    # File handles belong to the child process. No parent NetCDF lock is needed.
    with xr.open_dataset(source.path, cache=False) as dataset:
        return load_era5_window(dataset[source.name], time_dim, bounds, source.spatial, source.stride)


class Era5WindowPrefetcher:
    """One current window and at most one future window per ERA5 field."""

    def __init__(self, sources, time_dim, block_size, end_date):
        self._sources = sources
        self._time_dim = time_dim
        self._fields = {
            source.name: (field.get_index(time_dim), era5_time_chunk(field, time_dim))
            for source, field in sources
        }
        self._block_size = block_size
        self._end = None if end_date is None else pd.Timestamp(end_date)
        self._current = {}
        self._pending = {}
        self._lock = threading.Lock()
        self._pool = ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
        self._closed = False

    def _submit(self, source, bounds):
        return self._pool.submit(_read_era5_window, source, self._time_dim, bounds)

    def _read_field(self, source, field, timestamp, read_step):
        name = source.name
        index, time_chunk = self._fields[name]
        block_size = min(self._block_size, time_chunk)
        if block_size == 1:
            return read_step(source, field, timestamp)

        position = index.get_loc(timestamp)
        if not isinstance(position, (int, np.integer)):
            return read_step(source, field, timestamp)

        bounds = era5_window_bounds(position, time_chunk, block_size)
        current = self._current.get(name)
        if current is not None and current[0] == bounds:
            return current[1][position - bounds[0]]

        pending = self._pending.pop(name, None)
        if pending is not None and pending[0] == bounds:
            future = pending[1]
        else:
            if pending is not None:
                pending[1].cancel()
            future = self._submit(source, bounds)
        try:
            values = future.result()
        except RuntimeError as exc:
            if "NetCDF: HDF error" not in str(exc):
                raise
            logger.warning("ERA5 window read failed for %s at %s, retrying a single step: %s", name, timestamp, exc)
            return read_step(source, field, timestamp)

        self._current[name] = (bounds, values)
        return values[position - bounds[0]]

    def read_step(self, timestamp, read_step):
        with self._lock:
            if self._closed:
                raise RuntimeError("ERA5 window prefetcher is closed")
            values = tuple(self._read_field(source, field, timestamp, read_step) for source, field in self._sources)
            # Read all fields needed by this step before queuing any lookahead.
            upcoming = []
            for source, _ in self._sources:
                name = source.name
                current = self._current.get(name)
                if current is None or name in self._pending:
                    continue
                bounds, _ = current
                index, time_chunk = self._fields[name]
                stop = bounds[1]
                if stop >= len(index) or (self._end is not None and index[stop] > self._end):
                    continue
                next_bounds = era5_window_bounds(stop, time_chunk, min(self._block_size, time_chunk))
                upcoming.append((index[stop], source, next_bounds))
            # Field windows can end at different times. Queue the earliest first.
            for _, source, bounds in sorted(upcoming, key=lambda item: item[0]):
                self._pending[source.name] = (bounds, self._submit(source, bounds))
            return values

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pending.clear()
            self._current.clear()
