# -*- coding: utf-8 -*-
"""Streaming inference pipeline components for JAX E2E inference.

Three-layer concurrent pipeline (mirrors the proven Torch implementation):

    Prefetch Thread  : [Load_0]     [Load_2]
    Main Thread (XLA):       [Infer_0][D2H]    [Infer_1][D2H]
    PostProc Pool    :                    [RMSE+IWP+Save_0]

Components
----------
- ``StepDataPrefetcher``  – background data-loading thread with queue(maxsize=2)
- ``AsyncPostProcessor``  – thread-pool post-processing with semaphore back-pressure
- ``EvalMonitor``         – lightweight per-stage wall-clock monitor
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  StepDataPrefetcher
# ---------------------------------------------------------------------------

class StepDataPrefetcher:
    """Background thread that calls ``provider.load_step_data()`` ahead of the
    main inference loop, hiding I/O latency behind XLA computation.

    Parameters
    ----------
    provider : StepWiseDataProvider
        Data provider with a ``load_step_data(timestamp)`` method.
    target_times : sequence of pd.Timestamp
        Ordered timestamps to prefetch.
    spatial_transform_fn : callable or None
        Optional ``(step_data) -> step_data`` to apply in the prefetch thread
        (e.g. distributed spatial cropping / padding).
    maxsize : int
        Internal queue capacity (default 2).
    max_workers : int
        Number of background load workers. Values greater than 1 preserve
        target_times order while allowing multiple independent files to be
        loaded ahead of the main inference loop.
    """

    _SENTINEL = object()

    def __init__(
        self,
        provider: Any,
        target_times: Sequence,
        spatial_transform_fn: Callable | None = None,
        maxsize: int = 2,
        max_workers: int = 1,
    ):
        self._provider = provider
        self._target_times = target_times
        self._transform = spatial_transform_fn
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._max_workers = max(1, int(max_workers))

    # -- public API --

    def start(self) -> None:
        """Launch the background prefetch thread (daemon)."""
        self._thread = threading.Thread(target=self._run, daemon=True, name="Prefetch")
        self._thread.start()

    def get(self) -> dict:
        """Block until the next step_data dict is ready (or raise on error)."""
        item = self._queue.get()
        if item is self._SENTINEL:
            if self._error is not None:
                raise self._error
            raise StopIteration("Prefetcher exhausted")
        return item

    def close(self) -> None:
        """Signal the background thread to stop and drain the queue."""
        self._stop.set()
        # Drain remaining items so the thread can unblock on put()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)

    @property
    def error(self) -> BaseException | None:
        return self._error

    # -- internal --

    def _run(self) -> None:
        try:
            if self._max_workers > 1:
                self._run_parallel()
                return

            for ts in self._target_times:
                if self._stop.is_set():
                    break
                step_data = self._provider.load_step_data(ts)
                if self._transform is not None:
                    step_data = self._transform(step_data)
                self._queue.put(step_data)
        except Exception as exc:
            self._error = exc
        finally:
            # Sentinel tells the consumer there is nothing left
            try:
                self._queue.put(self._SENTINEL, timeout=5)
            except queue.Full:
                pass

    def _load_one(self, ts) -> dict:
        step_data = self._provider.load_step_data(ts)
        if self._transform is not None:
            step_data = self._transform(step_data)
        return step_data

    def _run_parallel(self) -> None:
        target_count = len(self._target_times)
        if target_count == 0:
            return

        next_submit = 0
        next_emit = 0
        in_flight: dict[int, Future] = {}
        buffer: dict[int, dict] = {}
        max_in_flight = max(self._max_workers, self._queue.maxsize or self._max_workers)

        with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="PrefetchLoad") as pool:
            while next_emit < target_count and not self._stop.is_set():
                while (
                    next_submit < target_count
                    and len(in_flight) < max_in_flight
                    and not self._stop.is_set()
                ):
                    in_flight[next_submit] = pool.submit(self._load_one, self._target_times[next_submit])
                    next_submit += 1

                if next_emit not in buffer:
                    future = in_flight.pop(next_emit)
                    buffer[next_emit] = future.result()

                while next_emit in buffer and not self._stop.is_set():
                    self._queue.put(buffer.pop(next_emit))
                    next_emit += 1


# ---------------------------------------------------------------------------
#  AsyncPostProcessor
# ---------------------------------------------------------------------------

class AsyncPostProcessor:
    """Thread-pool executor with semaphore-based back-pressure.

    When the number of outstanding (submitted but not yet collected) tasks
    reaches ``max_outstanding``, ``submit()`` blocks the caller until at least
    one task completes – preventing unbounded memory growth.

    Parameters
    ----------
    max_workers : int
        Number of worker threads in the pool (default 4).
    max_outstanding : int
        Maximum number of tasks that can be in-flight before back-pressure
        blocks the caller (default 8).
    """

    def __init__(self, max_workers: int = 4, max_outstanding: int = 8):
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="PostProc",
        )
        self._semaphore = threading.Semaphore(max_outstanding)
        self._max_outstanding = max_outstanding
        self._results_queue: queue.Queue = queue.Queue()
        self._futures: list[Future] = []
        self._first_error: BaseException | None = None
        self._lock = threading.Lock()
        self._submitted = 0
        self._completed = 0

    # -- public API --

    def submit(self, fn: Callable, *args: Any, **kwargs: Any) -> None:
        """Submit *fn* for async execution.  Blocks if back-pressure is active."""
        self._semaphore.acquire()

        def _wrapped():
            try:
                result = fn(*args, **kwargs)
                self._results_queue.put(result)
            except Exception as exc:
                with self._lock:
                    if self._first_error is None:
                        self._first_error = exc
                self._results_queue.put(exc)
            finally:
                with self._lock:
                    self._completed += 1
                self._semaphore.release()

        future = self._pool.submit(_wrapped)
        self._futures.append(future)
        with self._lock:
            self._submitted += 1

    def try_collect(self) -> list[Any]:
        """Non-blocking: return all results that have completed since last call.

        Exceptions raised by worker tasks are *not* re-raised here; they will
        be propagated on ``drain()``.
        """
        collected: list[Any] = []
        while True:
            try:
                item = self._results_queue.get_nowait()
                if not isinstance(item, Exception):
                    collected.append(item)
            except queue.Empty:
                break
        return collected

    def get_snapshot(self) -> dict[str, int]:
        """Return a dict of live congestion counters."""
        with self._lock:
            outstanding = self._submitted - self._completed
            return {
                "submitted": self._submitted,
                "completed": self._completed,
                "running": min(outstanding, self._pool._max_workers),
                "outstanding": outstanding,
                "max_outstanding": self._max_outstanding,
            }

    def drain(self) -> None:
        """Block until every submitted task has finished.  Re-raises the first
        worker exception if any occurred."""
        for future in self._futures:
            future.result()
        if self._first_error is not None:
            raise self._first_error

    def shutdown(self) -> None:
        """Shutdown the thread pool (after ``drain()``)."""
        self._pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
#  EvalMonitor
# ---------------------------------------------------------------------------

class EvalMonitor:
    """Lightweight wall-clock timer for ``pre / infer / post`` stages.

    Usage::

        mon = EvalMonitor()
        for step in loop:
            mon.start_step()          # begin a new step

            mon.end_stage("pre")      # data loading done
            ...
            mon.end_stage("infer")    # inference + D2H done
            ...
            mon.end_stage("post")     # post-processing submitted

    The monitor records cumulative time per stage and provides running
    averages via ``get_averages()``.
    """

    def __init__(self) -> None:
        self._cumulative: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._last_tick: float = 0.0

    def start_step(self) -> None:
        """Mark the beginning of a new step."""
        self._last_tick = time.perf_counter()

    def end_stage(self, stage: str) -> None:
        """Mark the end of *stage* and record its elapsed time."""
        now = time.perf_counter()
        elapsed = now - self._last_tick
        self._cumulative[stage] = self._cumulative.get(stage, 0.0) + elapsed
        self._counts[stage] = self._counts.get(stage, 0) + 1
        self._last_tick = now

    def get_averages(self) -> dict[str, float]:
        """Return per-stage mean elapsed time (seconds)."""
        return {
            stage: self._cumulative[stage] / max(self._counts[stage], 1)
            for stage in self._cumulative
        }

    def reset(self) -> None:
        self._cumulative.clear()
        self._counts.clear()
        self._last_tick = 0.0
