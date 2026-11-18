"""Read independent NetCDF spectrum chunks with persistent CPU processes."""

from concurrent.futures import ProcessPoolExecutor, wait
from itertools import product
from multiprocessing import get_context, shared_memory
import threading

import numpy as np


def _read_chunk_group(path, dimensions, tasks, shared_name, output_shape):
    # Keep model/JAX imports out of this worker module.
    import xarray as xr

    memory = shared_memory.SharedMemory(name=shared_name)
    output = np.ndarray(output_shape, dtype=np.float32, buffer=memory.buf)
    try:
        with xr.open_dataset(path, decode_timedelta=False) as dataset:
            variable = dataset["d2fd"]
            for source_bounds, output_bounds in tasks:
                selection = {
                    dim: slice(start, stop)
                    for dim, (start, stop) in zip(dimensions, source_bounds)
                }
                # xarray preserves the existing fill-value and scale/offset decoding.
                values = 10 ** variable.isel(selection).values
                destination = tuple(slice(start, stop) for start, stop in output_bounds)
                output[destination] = values
    finally:
        del output
        memory.close()


class ChunkedSpectrumReader:
    """Load one spectrum into shared memory using disjoint storage chunks.

    ``selection`` contains four unit-stride index slices in source dimension
    order (direction, frequency, latitude, longitude). Results own their memory
    and have the provider's [longitude, latitude, direction, frequency] layout.
    Concurrent callers share a persistent pool and serialize complete reads to
    bound shared-memory use to one spectrum.
    """

    def __init__(self, workers):
        if workers < 1:
            raise ValueError("Spectrum read workers must be positive")
        self.workers = workers
        self._pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"),
        )
        self._lock = threading.Lock()
        self._closed = False

    def read(self, path, dimensions, shape, chunks, selection):
        bounds = [index.indices(size) for index, size in zip(selection, shape)]
        if len(bounds) != 4 or any(step != 1 or stop <= start for start, stop, step in bounds):
            raise ValueError("Spectrum selection must have four nonempty unit-stride slices")

        # A contiguous variable gets one task, avoiding repeated full-file reads.
        chunks = shape if chunks is None else chunks
        ranges = [
            range(start // chunk * chunk, stop, chunk)
            for (start, stop, _), chunk in zip(bounds, chunks)
        ]

        # distribute the tasks across the worker pool, each task reading a disjoint chunk of the spectrum.
        tasks = []
        for origin in product(*ranges):
            source = tuple(
                (max(offset, start), min(offset + chunk, stop))
                for offset, chunk, (start, stop, _) in zip(origin, chunks, bounds)
            )
            relative = tuple(
                (left - start, right - start)
                for (left, right), (start, _, _) in zip(source, bounds)
            )
            tasks.append((source, relative))

        selected_shape = tuple(stop - start for start, stop, _ in bounds)
        output_shape = selected_shape
        with self._lock:
            if self._closed:
                raise RuntimeError("Spectrum reader is closed")
            # allocate a shared memory buffer for the output, which will be filled by the worker processes.
            memory = shared_memory.SharedMemory(
                create=True, size=int(np.prod(output_shape)) * np.dtype(np.float32).itemsize
            )
            futures = []
            try:
                group_count = min(self.workers, len(tasks))
                for index in range(group_count):
                    # Submit a group of tasks to the worker pool, 
                    # each reading a disjoint chunk of the spectrum into the shared memory buffer.
                    futures.append(self._pool.submit(
                        _read_chunk_group, str(path), tuple(dimensions),
                        tasks[index::group_count], memory.name, output_shape,
                    ))
                wait(futures)
                for future in futures:
                    future.result()
                # Detach from shared memory before handing data to the prefetch queue.
                output = np.ndarray(output_shape, dtype=np.float32, buffer=memory.buf)
                return output.copy().transpose(3, 2, 0, 1)
            finally:
                # Also wait if submission failed partway, before releasing the buffer.
                wait(futures)
                memory.close()
                memory.unlink()

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._pool.shutdown(wait=True)
