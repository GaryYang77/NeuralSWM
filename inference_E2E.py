# -*- coding: utf-8 -*-
"""
End-to-End (E2E) Streaming Inference for NeuralWave

Step-by-step streaming inference: starting from START_DATE (or checkpoint), auto-regressively
advancing hour by hour to END_DATE. Each step retains only spec_next. Checkpoint spectra are
saved at CHECKPOINT_TIME intervals and integral parameters at IWP_SAVE_INTERVAL intervals.
Memory usage is reduced from O(L × W × H × D × F) to O(W × H × D × F).

**Multi-threaded optimization**
  1. StepDataPrefetcher   – background thread prefetches next step's NC data (I/O overlaps GPU inference)
  2. AsyncPostProcessor   – thread pool for async RMSE/IWP computation + file saving (CPU post-processing overlaps GPU inference)
  3. Semaphore backpressure – prevents memory bloat when GPU produces faster than post-processing consumes

@author: Yang
"""

import os
import re
import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor, Future
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.compiler
from tqdm import tqdm
import pandas as pd
from typing import List, Optional, Dict, Set, Any
import logging
from datetime import datetime
import gin
import argparse
import json
import warnings

from utils.norm_utils import load_input_norm
from neuralwave import NeuralWave
from utils.utils import calculate_wave_parameters, calculate_stokes_drift_vector_e2e, _wavenumber_from_omega_np
from dataset_source import StepWiseDataProvider

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# TF32 acceleration
torch.set_float32_matmul_precision('high')
torch.compiler.cudagraph_mark_step_begin()

# Suppress irrelevant cfgrib/eccodes warnings
logging.getLogger("cfgrib").setLevel(logging.ERROR)
logging.getLogger("eccodes").setLevel(logging.ERROR)
logging.getLogger("ecCodes").setLevel(logging.ERROR)


class _SuppressIndexWarning(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = str(record.getMessage())
        if "Ignoring index file" in msg and "incompatible with GRIB file" in msg:
            return False
        return True


logging.getLogger().addFilter(_SuppressIndexWarning())

# Read/write lock separation: GRIB decoding does not depend on HDF5, no lock needed.
# _nc_read_lock  — protects .sel() reads on pre-opened ERA5 NC handles (held briefly)
# _nc_write_lock — protects checkpoint NC writes (infrequent, typically once per month)
_nc_read_lock = threading.Lock()
_nc_write_lock = threading.Lock()


# ============================================================================
# Directory setup
# ============================================================================

def setup_directories(results_dir: str):
    """Create all required output directories."""
    logger.info(f"Setting up results directory at: {results_dir}")
    subdirs = [
        "checkpoint_spectra",
        "integral_parameters/prediction",
        "integral_parameters/label",
        "metrics",
        "logs",
    ]
    for subdir in subdirs:
        os.makedirs(os.path.join(results_dir, subdir), exist_ok=True)


# ============================================================================
# Model loading
# ============================================================================

def load_model(
    model_path: Optional[str],
    config_file: str,
    ds_info: Dict,
    device: torch.device,
    compile_model: bool = True,
) -> nn.Module:
    """Load model, set wave environment, and optionally compile."""
    logger.info(f"Loading gin config from {config_file}")
    gin.clear_config()
    gin.parse_config_file(config_file)

    logger.info("Initializing model...")
    model = NeuralWave()
    theta_deg = np.asarray(ds_info['theta'])
    theta_rad = ((180.0 - theta_deg) % 360.0) * np.pi / 180.0
    model.set_wave_environment(
        lon=torch.tensor(np.asarray(ds_info['lon']), dtype=torch.float32, device=device),
        lat=torch.tensor(np.asarray(ds_info['lat']), dtype=torch.float32, device=device),
        theta=torch.tensor(theta_rad, dtype=torch.float32, device=device),
        freq=torch.tensor(np.asarray(ds_info['freq']), dtype=torch.float32, device=device),
    )
    model.to(device)
    model.eval()

    if compile_model:
        try:
            model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
            logger.info("Model compiled for inference.")
        except Exception as e:
            logger.warning(f"torch.compile failed; using eager mode. Reason: {e}")

    if model_path:
        logger.info(f"Loading model weights from {model_path}")
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)

    return model


# ============================================================================
# RMSE helpers
# ============================================================================

def _rmse_masked(pred: np.ndarray, label: np.ndarray, mask: np.ndarray):
    """Compute RMSE with mask. Returns (rmse, sum_sq_err, n)."""
    m = mask.astype(bool)
    valid = m & (~np.isnan(pred)) & (~np.isnan(label))
    n = int(valid.sum())
    if n == 0:
        return np.nan, 0.0, 0
    se = (pred[valid] - label[valid]) ** 2
    return float(np.sqrt(se.mean())), float(se.sum()), n


def _circular_rmse_deg_masked(pred_deg: np.ndarray, label_deg: np.ndarray, mask: np.ndarray):
    """Circular RMSE (degrees). Returns (rmse, sum_sq_err, n)."""
    m = mask.astype(bool)
    pr = np.deg2rad(pred_deg)
    lr = np.deg2rad(label_deg)
    cos_d = np.clip(np.cos(pr) * np.cos(lr) + np.sin(pr) * np.sin(lr), -1.0, 1.0)
    delta_deg = np.rad2deg(np.arccos(cos_d))
    valid = m & (~np.isnan(delta_deg))
    n = int(valid.sum())
    if n == 0:
        return np.nan, 0.0, 0
    se = (delta_deg[valid]) ** 2
    return float(np.sqrt(se.mean())), float(se.sum()), n


# ============================================================================
# Output params helpers
# ============================================================================

def _parse_output_params(output_params: Optional[Set[str] | str]) -> Optional[Set[str]]:
    if output_params is None:
        return None
    if isinstance(output_params, set):
        return {str(p).strip().lower() for p in output_params}
    if isinstance(output_params, (list, tuple)):
        return {str(p).strip().lower() for p in output_params}
    s = str(output_params).strip()
    if not s or s.lower() in ("all", "*"):
        return None
    try:
        import ast
        if s[0] in "{[()":
            val = ast.literal_eval(s)
            if isinstance(val, (set, list, tuple)):
                return {str(p).strip().lower() for p in val}
            return {str(val).strip().lower()}
    except Exception:
        pass
    parts = [p.strip() for p in s.replace(';', ',').split(',') if p.strip()]
    return {p.lower() for p in parts} if parts else None


def _resolve_output_params(output_params: Optional[Set[str]]) -> Optional[Set[str]]:
    if output_params is None:
        return None
    resolved = set()
    for p in output_params:
        if p in {'stokes', 'stokes_drift', 'stokes_drift_vector'}:
            resolved.update({'stokes_u', 'stokes_v'})
        elif p in {'u_st', 'stokes_u'}:
            resolved.add('stokes_u')
        elif p in {'v_st', 'stokes_v'}:
            resolved.add('stokes_v')
        else:
            resolved.add(p)
    return resolved


# ============================================================================
# Checkpoint spectra I/O
# ============================================================================

def _save_checkpoint_spectrum(
    spec_data,
    timestamp: pd.Timestamp,
    ds_info: Dict,
    results_dir: str,
):
    """Save spec_next to {results_dir}/checkpoint_spectra/DWS_yyyymmdd_hh.nc

    Parameters
    ----------
    spec_data : torch.Tensor | np.ndarray
        Accepts GPU/CPU Tensor or numpy array, compatible with sync/async calls.
    """
    if isinstance(spec_data, torch.Tensor):
        spec_np = spec_data.detach().cpu().numpy()
    else:
        spec_np = np.asarray(spec_data)
    # spec_next shape: [1, W, H, D, F] → squeeze batch → [W, H, D, F]
    if spec_np.ndim == 5:
        spec_np = spec_np[0]

    coords = {
        'lon': ds_info['lon'],
        'lat': ds_info['lat'],
        'direction': ds_info['theta'],
        'frequency': ds_info['freq'],
    }
    ds = xr.Dataset(
        {'spectrum': (('lon', 'lat', 'direction', 'frequency'), spec_np)},
        coords=coords,
    )
    ds.attrs['timestamp'] = str(timestamp)
    ds.attrs['created'] = datetime.now().isoformat()
    ds.attrs['description'] = f'NeuralWave checkpoint spectrum at {timestamp}'

    filename = f"DWS_{timestamp.strftime('%Y%m%d_%H')}.nc"
    path = os.path.join(results_dir, "checkpoint_spectra", filename)
    ds.to_netcdf(path)
    logger.info(f"Checkpoint spectrum saved: {path}")


def _load_checkpoint_spectrum(checkpoint_path: str, device: torch.device):
    """Restore spec_next and its timestamp from a checkpoint NC file.

    Returns
    -------
    spec_next : torch.Tensor  [1, W, H, D, F]
    timestamp : pd.Timestamp
    """
    ds = xr.open_dataset(checkpoint_path)
    spec_np = ds['spectrum'].values  # [W, H, D, F]

    # Parse timestamp from file attributes or filename
    timestamp = None
    if 'timestamp' in ds.attrs:
        timestamp = pd.Timestamp(ds.attrs['timestamp'])
    ds.close()

    if timestamp is None:
        # Parse from filename DWS_yyyymmdd_hh.nc
        basename = os.path.basename(checkpoint_path)
        match = re.match(r'DWS_(\d{8})_(\d{2})\.nc', basename)
        if match:
            date_str, hour_str = match.groups()
            timestamp = pd.Timestamp(f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} {hour_str}:00:00")
        else:
            raise ValueError(f"Cannot parse timestamp from checkpoint filename: {basename}")

    spec_tensor = torch.from_numpy(spec_np).float().unsqueeze(0)  # [1, W, H, D, F]
    logger.info(f"Loaded checkpoint spectrum from {checkpoint_path}, timestamp={timestamp}")
    return spec_tensor, timestamp


# ============================================================================
# IWP (Integral Wave Parameters) saving
# ============================================================================

def _save_iwp_nc(
    params: Dict[str, np.ndarray],
    mask_2d: np.ndarray,
    timestamp: pd.Timestamp,
    ds_info: Dict,
    save_dir: str,
    output_params_resolved: Optional[Set[str]],
):
    """Save single-step integral wave parameters to IWP_yyyymmdd_hh.nc.

    params: dict with keys like 'swh', 'mwd', 'mwp', 'stokes_u', 'stokes_v'
            each value has shape [W, H]
    """
    coords = {'lon': ds_info['lon'], 'lat': ds_info['lat']}
    data_vars = {}

    if output_params_resolved is None:
        params_to_save = list(params.keys())
    else:
        params_to_save = [p for p in output_params_resolved if p in params]

    for p in params_to_save:
        data_vars[p] = (('lon', 'lat'), params[p])
    data_vars['mask'] = (('lon', 'lat'), mask_2d.astype(np.uint8))

    ds = xr.Dataset(data_vars, coords=coords)
    ds.attrs['timestamp'] = str(timestamp)
    ds.attrs['created'] = datetime.now().isoformat()

    filename = f"IWP_{timestamp.strftime('%Y%m%d_%H')}.nc"
    path = os.path.join(save_dir, filename)
    ds.to_netcdf(path)
    return path


def _save_iwp_npy(
    params: Dict[str, np.ndarray],
    mask_2d: np.ndarray,
    timestamp: pd.Timestamp,
    ds_info: Dict,
    save_dir: str,
    output_params_resolved: Optional[Set[str]],
):
    """Save single-step integral wave parameters to IWP_yyyymmdd_hh.npz (no HDF5 lock needed)."""
    save_dict: Dict[str, Any] = {}
    if output_params_resolved is None:
        params_to_save = list(params.keys())
    else:
        params_to_save = [p for p in output_params_resolved if p in params]
    for p in params_to_save:
        save_dict[p] = params[p]
    save_dict['mask'] = mask_2d.astype(np.uint8)
    save_dict['lon'] = ds_info['lon']
    save_dict['lat'] = ds_info['lat']
    save_dict['timestamp'] = str(timestamp)

    filename = f"IWP_{timestamp.strftime('%Y%m%d_%H')}.npz"
    path = os.path.join(save_dir, filename)
    np.savez(path, **save_dict)
    return path


def _precompute_stokes_weights(
    freq: np.ndarray,
    theta: np.ndarray,
    depth_1wh: np.ndarray,
    g: float = 9.81,
) -> Dict[str, np.ndarray]:
    """Precompute Stokes drift weight matrices (one-time Newton iteration) to avoid per-step recomputation.

    Parameters
    ----------
    freq   : [F]
    theta  : [D] degrees
    depth_1wh : [1, W, H]  static bathymetry

    Returns
    -------
    dict with 'weight_full' [1,W,H,1,F], 'cos_term' [1,1,1,D,1], 'sin_term' [1,1,1,D,1]
    """
    dtheta = np.abs(theta[1] - theta[0]) * np.pi / 180.0
    df = np.diff(freq, prepend=freq[0:1])
    theta_rad = theta * np.pi / 180.0
    omega = 2 * np.pi * freq

    # Newton iteration for wavenumber k — done only once
    k = _wavenumber_from_omega_np(omega, depth_1wh, g=g)  # [1, W, H, F]

    omega_r = omega.reshape((1,) * (k.ndim - 1) + omega.shape)          # [1,1,1,F]
    depth_exp = np.asarray(depth_1wh)[..., None]                         # [1,W,H,1]
    weight = (2 * g * k / (omega_r * np.tanh(2 * k * depth_exp) + 1e-16)) * k  # [1,W,H,F]

    df_b = df.reshape((1,) * (weight.ndim - 1) + df.shape)               # [1,1,1,F]
    weight_full = weight * df_b * dtheta                                  # [1,W,H,F]
    weight_full = weight_full[:, :, :, None, :]                           # [1,W,H,1,F]

    cos_term = np.cos(theta_rad)[None, None, None, :, None]              # [1,1,1,D,1]
    sin_term = np.sin(theta_rad)[None, None, None, :, None]              # [1,1,1,D,1]

    return {'weight_full': weight_full, 'cos_term': cos_term, 'sin_term': sin_term}


def _fast_stokes_drift(
    spectra_np: np.ndarray,
    stokes_cache: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Fast Stokes drift using precomputed weights. spectra: [1, W, H, D, F]"""
    u = np.sum(spectra_np * stokes_cache['weight_full'] * stokes_cache['cos_term'], axis=(-2, -1))
    v = np.sum(spectra_np * stokes_cache['weight_full'] * stokes_cache['sin_term'], axis=(-2, -1))
    return {'u_st': u, 'v_st': v}


def _compute_iwp_single_step(
    spec: torch.Tensor,
    bathy: np.ndarray,
    ds_info: Dict,
    output_params_resolved: Optional[Set[str]],
    stokes_cache: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Compute integral wave parameters for a single step spec [1, W, H, D, F], returning {name: [W, H]}."""
    spec_np = spec.detach().cpu().numpy()
    # calculate_wave_parameters expects [..., D, F] — works with [1, W, H, D, F]
    raw_params = calculate_wave_parameters(spec_np, ds_info['freq'], ds_info['theta'], use_dask=False)
    # raw_params values shape: [1, W, H] → squeeze → [W, H]
    result = {}
    for k, v in raw_params.items():
        result[k] = np.squeeze(v, axis=0) if v.ndim > 2 else v

    # Stokes drift
    compute_stokes = (output_params_resolved is None) or \
                     ('stokes_u' in output_params_resolved) or \
                     ('stokes_v' in output_params_resolved)
    if compute_stokes:
        if stokes_cache is not None:
            stokes = _fast_stokes_drift(spec_np, stokes_cache)
        else:
            depth_np = bathy[np.newaxis]  # [1, W, H]
            stokes = calculate_stokes_drift_vector_e2e(
                spec_np, ds_info['freq'], ds_info['theta'], depth_np, use_dask=False,
            )
        result['stokes_u'] = np.squeeze(stokes['u_st'], axis=0)
        result['stokes_v'] = np.squeeze(stokes['v_st'], axis=0)

    return result


# ============================================================================
# Threaded Pipeline Components
# ============================================================================

class StepDataPrefetcher:
    """Background thread that prefetches next step's NC data, overlapping I/O with GPU inference.

    Usage::

        prefetcher = StepDataPrefetcher(provider, target_times)
        prefetcher.start()
        for step in range(len(target_times)):
            step_data = prefetcher.get()   # blocks until data is ready
            ...  # GPU inference
        prefetcher.close()
    """

    def __init__(self, provider: StepWiseDataProvider, target_times: list):
        self._provider = provider
        self._times = list(target_times)
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[Exception] = None

    def start(self):
        """Start the prefetch thread."""
        self._thread = threading.Thread(target=self._run, daemon=True, name="Prefetcher")
        self._thread.start()

    def _run(self):
        """Background loop: load each step's data sequentially into the queue.

        I/O split strategy:
          - GRIB/cfgrib spectrum decoding: independent of HDF5, **no lock**
          - ERA5 NC handle .sel(): uses _nc_read_lock **briefly**
        """
        try:
            for ts in self._times:
                if self._stop_event.is_set():
                    break
                # 1) GRIB spectrum — no lock (cfgrib/eccodes independent of HDF5)
                spec = self._provider._read_single_spectrum(ts)
                spec = np.nan_to_num(spec, nan=0.0)

                # 2) ERA5 forcings — brief read lock (protects pre-opened NC handle .sel())
                with _nc_read_lock:
                    era5 = self._provider._read_single_step_forcings(ts)

                # 3) Assemble Tensors (consistent with load_step_data)
                spec_label = torch.from_numpy(spec).float().unsqueeze(0).unsqueeze(0)
                forcings = torch.from_numpy(era5['forcings']).float().unsqueeze(0).unsqueeze(0)
                bathy = torch.from_numpy(era5['bathy']).float().unsqueeze(0).unsqueeze(0)
                mask = torch.from_numpy(era5['mask']).bool()
                mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1)

                data = {
                    'spec_label': spec_label,
                    'forcings': forcings,
                    'bathy': bathy,
                    'mask': mask,
                }
                self._queue.put(data)
        except Exception as e:
            self._error = e
            logger.error(f"Prefetcher thread error: {e}", exc_info=True)
            # Put sentinel to unblock main thread
            self._queue.put(None)

    def get(self) -> Dict:
        """Get next prefetched data (blocks until ready)."""
        data = self._queue.get()
        if data is None and self._error is not None:
            raise self._error
        return data

    def close(self):
        """Safely terminate the prefetch thread."""
        self._stop_event.set()
        # Drain the queue to unblock any pending put()
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)


class AsyncPostProcessor:
    """Thread pool async post-processing manager: RMSE computation + IWP calculation + file I/O.

    Uses Semaphore for backpressure: when outstanding tasks reach max_outstanding,
    submit() blocks the main thread, preventing memory bloat when GPU inference
    outpaces post-processing.

    Usage::

        pp = AsyncPostProcessor(max_workers=2, max_outstanding=4)
        ...
        pp.submit(fn, *args)          # non-blocking (or blocked by backpressure)
        metrics = pp.try_collect()    # non-blocking, get latest completed result
        ...
        pp.drain()                    # wait for all tasks to complete
        pp.shutdown()
    """

    def __init__(self, max_workers: int = 2, max_outstanding: int = 4):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="PostProc")
        self._semaphore = threading.Semaphore(max_outstanding)
        self._max_outstanding = max_outstanding
        self._futures: list[Future] = []
        self._results_queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._first_error: Optional[BaseException] = None
        self._submitted = 0
        self._completed = 0
        self._running = 0

    def submit(self, fn, *args, **kwargs):
        """Submit a post-processing task. Subject to semaphore backpressure."""
        # Check if any previous task has failed; if so, raise immediately
        self._check_error()
        self._semaphore.acquire()  # backpressure: blocks if queue is full

        with self._lock:
            self._submitted += 1

        def _wrapped():
            with self._lock:
                self._running += 1
            try:
                result = fn(*args, **kwargs)
                self._results_queue.put(result)
                return result
            except Exception as e:
                logger.error(f"PostProcessor task error: {e}", exc_info=True)
                with self._lock:
                    if self._first_error is None:
                        self._first_error = e
                raise
            finally:
                with self._lock:
                    self._running -= 1
                    self._completed += 1
                self._semaphore.release()

        fut = self._pool.submit(_wrapped)
        with self._lock:
            self._futures.append(fut)

    def _check_error(self):
        """Raise an exception if any post-processing task has failed."""
        with self._lock:
            if self._first_error is not None:
                raise RuntimeError(
                    f"Post-processing thread failed: {self._first_error}"
                ) from self._first_error

    def try_collect(self) -> Optional[Dict]:
        """Non-blocking: get the latest completed post-processing result (for tqdm display)."""
        latest = None
        try:
            while True:
                latest = self._results_queue.get_nowait()
        except queue.Empty:
            pass
        return latest

    def collect_all(self) -> list[Dict]:
        """Non-blocking: collect all completed results."""
        results = []
        try:
            while True:
                results.append(self._results_queue.get_nowait())
        except queue.Empty:
            pass
        return results

    def get_snapshot(self) -> Dict[str, int]:
        """Return a snapshot of thread pool congestion."""
        with self._lock:
            submitted = self._submitted
            completed = self._completed
            running = self._running
        return {
            'submitted': submitted,
            'completed': completed,
            'running': running,
            'outstanding': submitted - completed,
            'max_outstanding': self._max_outstanding,
        }

    def drain(self):
        """Wait for all submitted tasks to complete and propagate exceptions."""
        with self._lock:
            futs = list(self._futures)
        for f in futs:
            f.result()  # raises if post-processing errored
        # Final check
        self._check_error()

    def shutdown(self):
        """Shut down the thread pool."""
        self._pool.shutdown(wait=True)


def _postprocess_one_step(
    *,
    spec_pred_np: np.ndarray,
    spec_label_np: np.ndarray,
    mask_2d_np: np.ndarray,
    bathy_np: Optional[np.ndarray],
    current_time: pd.Timestamp,
    step: int,
    total_steps: int,
    has_nan: bool,
    ds_info: Dict,
    results_dir: str,
    resolved_output: Optional[Set[str]],
    iwp_save_interval: int,
    save_iwp_label: bool,
    save_checkpoint: bool,
    spec_pred_cpu_for_ckpt: Optional[np.ndarray],
    save_as: str = 'nc',
    stokes_cache: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Single-step post-processing (executed in post-processing thread pool).

    Performs the following:
      1. calculate_wave_parameters → RMSE
      2. Conditionally save IWP (prediction + optional label)
      3. Conditionally save checkpoint spectrum (always NC format)
      4. Return RMSE metrics dict

    Parameters (additional)
    ----------
    save_as : str
        IWP save format: 'nc' or 'npy'. 'npy' mode requires no HDF5 lock.
    stokes_cache : dict or None
        Precomputed weights from _precompute_stokes_weights, skipping Newton iteration.

    Returns
    -------
    dict : {step, time, swh_rmse, mwd_rmse, mwp_rmse, has_nan, post_time}
    """
    t0 = time.perf_counter()
    freq = ds_info['freq']
    theta = ds_info['theta']

    # --- RMSE ---
    pred_params = calculate_wave_parameters(spec_pred_np, freq, theta, use_dask=False)
    label_params = calculate_wave_parameters(spec_label_np, freq, theta, use_dask=False)

    mask_exp = mask_2d_np[np.newaxis, :, :]  # [1, W, H]

    swh_rmse, _, _ = _rmse_masked(pred_params['swh'], label_params['swh'], mask_exp)
    mwp_rmse, _, _ = _rmse_masked(pred_params['mwp'], label_params['mwp'], mask_exp)
    mwd_rmse, _, _ = _circular_rmse_deg_masked(pred_params['mwd'], label_params['mwd'], mask_exp)

    # --- Log (every 100 steps or last step) ---
    if step % 100 == 0 or step == total_steps - 1:
        logger.info(f"Step {step}/{total_steps} | {current_time} | "
                    f"SWH_RMSE={swh_rmse:.3f}m  MWD_RMSE={mwd_rmse:.2f}°  MWP_RMSE={mwp_rmse:.3f}s"
                    f"{' [NaN!]' if has_nan else ''}")

    # --- Checkpoint spectrum save (always NC, protected by _nc_write_lock) ---
    if save_checkpoint and spec_pred_cpu_for_ckpt is not None:
        with _nc_write_lock:
            _save_checkpoint_spectrum(spec_pred_cpu_for_ckpt, current_time, ds_info, results_dir)

    # --- IWP save ---
    should_save_iwp = (iwp_save_interval > 0 and
                       (step % iwp_save_interval == 0 or step == total_steps - 1))
    if should_save_iwp and bathy_np is not None:
        # Reuse already computed pred_params (swh, mwd, mwp) and compute Stokes drift as needed
        pred_iwp: Dict[str, np.ndarray] = {}
        for k, v in pred_params.items():
            pred_iwp[k] = np.squeeze(v, axis=0) if v.ndim > 2 else v

        compute_stokes = (resolved_output is None) or \
                         ('stokes_u' in resolved_output) or \
                         ('stokes_v' in resolved_output)
        if compute_stokes:
            if stokes_cache is not None:
                stokes = _fast_stokes_drift(spec_pred_np, stokes_cache)
            else:
                depth_np = bathy_np[np.newaxis]
                stokes = calculate_stokes_drift_vector_e2e(
                    spec_pred_np, freq, theta, depth_np, use_dask=False,
                )
            pred_iwp['stokes_u'] = np.squeeze(stokes['u_st'], axis=0)
            pred_iwp['stokes_v'] = np.squeeze(stokes['v_st'], axis=0)

        _save_fn = _save_iwp_npy if save_as == 'npy' else _save_iwp_nc
        if save_as == 'npy':
            # npy does not depend on HDF5, no lock needed
            _save_fn(
                pred_iwp, mask_2d_np, current_time, ds_info,
                os.path.join(results_dir, "integral_parameters", "prediction"),
                resolved_output,
            )
        else:
            with _nc_write_lock:
                _save_fn(
                    pred_iwp, mask_2d_np, current_time, ds_info,
                    os.path.join(results_dir, "integral_parameters", "prediction"),
                    resolved_output,
                )

        # Label IWP (optional)
        if save_iwp_label:
            label_iwp = _compute_iwp_single_step(
                torch.from_numpy(spec_label_np).float(), bathy_np, ds_info,
                resolved_output, stokes_cache=stokes_cache,
            )
            if save_as == 'npy':
                _save_fn(
                    label_iwp, mask_2d_np, current_time, ds_info,
                    os.path.join(results_dir, "integral_parameters", "label"),
                    resolved_output,
                )
            else:
                with _nc_write_lock:
                    _save_fn(
                        label_iwp, mask_2d_np, current_time, ds_info,
                        os.path.join(results_dir, "integral_parameters", "label"),
                        resolved_output,
                    )

    return {
        'step': step,
        'time': current_time,
        'swh_rmse': swh_rmse,
        'mwd_rmse': mwd_rmse,
        'mwp_rmse': mwp_rmse,
        'has_nan': has_nan,
        'post_time': time.perf_counter() - t0,
    }


# ============================================================================
# Main E2E inference loop
# ============================================================================

def run_e2e_inference(
    spectrum_dir: str,
    wave_nc: str,
    wind_nc: str,
    model_path: str,
    config_file: str,
    results_dir: str,
    start_date: str,
    end_date: str,
    checkpoint_times: Optional[List[str]] = None,
    checkpoint_ini_state: Optional[str] = None,
    iwp_save_interval: int = 1,
    save_iwp_label: bool = False,
    device_str: str = "cuda:0",
    compile_model: bool = True,
    rescale_forcings: bool = False,
    norm_stats_path: str = "./data/data_validate_norm_stats.json",
    input_norm_path: Optional[str] = None,
    output_params: Optional[Set[str]] = None,
    # ---- Multi-threaded pipeline parameters ----
    num_workers: int = 2,
    max_outstanding: int = 4,
    enable_prefetch: bool = True,
    enable_async: bool = True,
    eval_mode: bool = False,
    save_as: str = 'nc',
):
    """E2E step-by-step streaming inference main function (multi-threaded pipeline).

    Auto-regressively infers from start_date to end_date hour by hour, retaining only spec_next
    per step. Checkpoint spectra are saved at checkpoint_times, and integral parameters are saved
    at iwp_save_interval.

    Multi-threaded architecture::

        Prefetch Thread  : [Load_0][Load_1]          [Load_2]          ...
        Main Thread (GPU):        [Infer_0][d2h]     [Infer_1][d2h]   ...
        PostProc Pool    :                  [RMSE+IWP+Save_0] [RMSE+IWP+Save_1] ...

    Additional Parameters
    ----------
    num_workers : int
        Number of post-processing thread pool workers (default: 2)
    max_outstanding : int
        Max queued post-processing tasks for backpressure control (default: 4)
    enable_prefetch : bool
        Enable data prefetch thread (False falls back to synchronous loading on main thread)
    enable_async : bool
        Enable async post-processing (False falls back to serial post-processing)
    eval_mode : bool
        Enable performance monitoring (real-time pre/gpu/post timing and thread congestion output)
    save_as : str
        IWP save format: 'nc' or 'npy'. 'npy' requires no HDF5 lock and is significantly faster.
    """
    # Validate save_as
    save_as = save_as.strip().lower()
    if save_as not in ('nc', 'npy'):
        raise ValueError(f"--save-as must be 'nc' or 'npy', got '{save_as}'")
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 1. Create output directories
    setup_directories(results_dir)

    # 2. Add file log handler, persisted to {results_dir}/logs/
    log_file = os.path.join(results_dir, "logs", f"e2e_inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)
    logger.info(f"Log file: {log_file}")

    # 3. Initialize StepWiseDataProvider
    logger.info("Initializing StepWiseDataProvider...")
    provider = StepWiseDataProvider(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path if rescale_forcings else None,
    )
    ds_info = {
        'lon': np.asarray(provider.spec_lon),
        'lat': np.asarray(provider.spec_lat),
        'theta': np.arange(7.5, 352.5 + 15, 15),               # 24 directions
        'freq': np.full(30, 0.03453) * (1.1 ** np.arange(30)),  # 30 log-spaced freqs
    }
    logger.info(f"Grid: lon={len(ds_info['lon'])}, lat={len(ds_info['lat'])}, "
                f"theta={len(ds_info['theta'])}, freq={len(ds_info['freq'])}")

    # 4. Load model
    model = load_model(model_path, config_file, ds_info, device, compile_model=compile_model)

    input_norm = None
    if input_norm_path:
        if os.path.exists(input_norm_path):
            input_norm = load_input_norm(input_norm_path, device)
            logger.info(f"Loaded input normalization stats from {input_norm_path}")
        else:
            logger.warning(f"Input normalization file not found: {input_norm_path}")

    # 5. Resolve output_params
    resolved_output = _resolve_output_params(output_params)
    logger.info(f"IWP save format: {save_as}")

    # 5.5 Precompute Stokes drift weights (bathymetry is static; compute once to avoid per-step Newton iteration)
    stokes_cache: Optional[Dict[str, np.ndarray]] = None
    try:
        with _nc_read_lock:
            init_era5 = provider._read_single_step_forcings(effective_start)
        init_bathy = init_era5['bathy']  # [W, H]
        logger.info(f"Pre-computing Stokes drift weights (bathy shape={init_bathy.shape})...")
        stokes_cache = _precompute_stokes_weights(
            ds_info['freq'], ds_info['theta'], init_bathy[np.newaxis], g=9.81,
        )
        logger.info("Stokes drift weights cached (Newton iteration done once).")
    except Exception as e:
        logger.warning(f"Failed to precompute Stokes weights, will fallback to per-step Newton: {e}")
        stokes_cache = None

    # 6. Build time axis
    effective_start = pd.Timestamp(start_date)
    effective_end = pd.Timestamp(end_date)

    # 7. Get initial field
    if checkpoint_ini_state:
        spec_next, ckpt_ts = _load_checkpoint_spectrum(checkpoint_ini_state, device)
        effective_start = ckpt_ts
        logger.info(f"Resuming from checkpoint: {checkpoint_ini_state}, start_date overridden to {effective_start}")
    else:
        logger.info(f"Loading initial spectrum from source for {effective_start}")
        spec_next = provider.load_initial_spectrum(effective_start)

    time_steps = pd.date_range(start=effective_start, end=effective_end, freq='H')
    total_steps = len(time_steps) - 1  # first is initial state
    logger.info(f"E2E inference: {effective_start} → {effective_end}, total steps = {total_steps}")

    if total_steps <= 0:
        logger.warning("No steps to run (start_date >= end_date or only 1 time point). Exiting.")
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()
        return

    # 8. Parse checkpoint times → set of pd.Timestamp
    ckpt_set: set = set()
    if checkpoint_times:
        for t in checkpoint_times:
            ckpt_set.add(pd.Timestamp(t.strip()))
        logger.info(f"Checkpoint times ({len(ckpt_set)}): {sorted(ckpt_set)}")

    # 9. Main inference loop (multi-threaded pipeline)
    spec_next = spec_next.to(device)
    target_times = time_steps[1:]  # exclude initial time

    # ---- Initialize Prefetcher ----
    prefetcher: Optional[StepDataPrefetcher] = None
    if enable_prefetch:
        prefetcher = StepDataPrefetcher(provider, target_times)
        prefetcher.start()
        logger.info(f"Prefetch thread started (queue_size=2)")

    # ---- Initialize AsyncPostProcessor ----
    postprocessor: Optional[AsyncPostProcessor] = None
    if enable_async:
        postprocessor = AsyncPostProcessor(max_workers=num_workers, max_outstanding=max_outstanding)
        logger.info(f"Async post-processor started (workers={num_workers}, max_outstanding={max_outstanding})")

    logger.info(f"Pipeline mode: prefetch={'ON' if enable_prefetch else 'OFF'}, "
                f"async_postproc={'ON' if enable_async else 'OFF'}")

    t_loop_start = time.perf_counter()

    # ---- Eval monitor accumulators ----
    pre_total = 0.0
    infer_total = 0.0
    post_total = 0.0
    pre_count = 0
    infer_count = 0
    post_count = 0

    try:
        pbar = tqdm(range(total_steps), desc="E2E Inference", unit="step")
        for step in pbar:
            current_time = target_times[step]

            # ---- A. Get data (prefetch or sync) ----
            t_pre_start = time.perf_counter()
            if prefetcher is not None:
                step_data = prefetcher.get()
            else:
                # Sync loading: split GRIB (no lock) + ERA5 (read lock)
                spec_sync = provider._read_single_spectrum(current_time)
                spec_sync = np.nan_to_num(spec_sync, nan=0.0)
                with _nc_read_lock:
                    era5_sync = provider._read_single_step_forcings(current_time)
                step_data = {
                    'spec_label': torch.from_numpy(spec_sync).float().unsqueeze(0).unsqueeze(0),
                    'forcings': torch.from_numpy(era5_sync['forcings']).float().unsqueeze(0).unsqueeze(0),
                    'bathy': torch.from_numpy(era5_sync['bathy']).float().unsqueeze(0).unsqueeze(0),
                    'mask': torch.from_numpy(era5_sync['mask']).bool().unsqueeze(0).unsqueeze(0).unsqueeze(-1),
                }
            pre_dt = time.perf_counter() - t_pre_start
            pre_total += pre_dt
            pre_count += 1

            forcings = step_data['forcings']      # [1, 1, W, H, 3]
            bathy = step_data['bathy']            # [1, 1, W, H]
            spec_label = step_data['spec_label']  # [1, 1, W, H, D, F]
            mask_full = step_data['mask']         # [1, 1, W, H, 1]

            # ---- B. GPU inference ----
            t_infer_start = time.perf_counter()
            with torch.no_grad():
                environments = {
                    'depth': bathy[:, 0].squeeze(-1).to(device),
                    'bathymetry': forcings[:, 0, :, :, 0].to(device),
                    'wind_u': forcings[:, 0, :, :, 1].to(device),
                    'wind_v': forcings[:, 0, :, :, 2].to(device),
                    'input_norm': input_norm,
                }

                boundary_condition = spec_label[:, 0].clone()
                # boundary_condition[:, 1:-1, 1:-1] = 0  # [1, lon, lat]
                # change bc here for Global
                boundary_condition[:, :, 1:-1] = 0  # [1, lon, lat]
                mask = mask_full.squeeze(-1).squeeze(1).clone()
                mask[boundary_condition.sum(dim=(-2, -1)) > 0] = 0

                if compile_model:
                    torch.compiler.cudagraph_mark_step_begin()

                spec_next = model(
                    spectra=spec_next.clone().to(device),
                    environments=environments,
                    mask=mask.to(device),
                    boundary_condition=boundary_condition.to(device),
                )

            # ---- C. NaN check + fast D2H copy ----
            has_nan = torch.isnan(spec_next).any().item()
            if has_nan:
                logger.warning(f"Step {step} ({current_time}): NaN detected in spec_next!")

            spec_next_cpu = spec_next.detach().cpu()
            infer_dt = time.perf_counter() - t_infer_start
            infer_total += infer_dt
            infer_count += 1

            # ---- D. Prepare numpy data for post-processing (all on main thread for thread safety) ----
            spec_pred_np = spec_next_cpu.numpy().copy()    # [1, W, H, D, F] — copy for independence
            spec_label_np = spec_label[:, 0].numpy().copy()  # [1, W, H, D, F]
            mask_2d_np = mask_full.squeeze(-1).squeeze(1).squeeze(0).numpy().copy()  # [W, H]

            # bathy is only extracted when IWP needs to be saved
            should_save_iwp = (iwp_save_interval > 0 and
                               (step % iwp_save_interval == 0 or step == total_steps - 1))
            bathy_np = bathy[:, 0].squeeze(0).numpy().copy() if should_save_iwp else None

            # Checkpoint spectrum data (numpy, to avoid post-processing thread holding GPU tensor)
            save_checkpoint = (current_time in ckpt_set)
            spec_ckpt_np = spec_pred_np if save_checkpoint else None

            # ---- E. Submit post-processing (async or sync) ----
            postproc_kwargs = dict(
                spec_pred_np=spec_pred_np,
                spec_label_np=spec_label_np,
                mask_2d_np=mask_2d_np,
                bathy_np=bathy_np,
                current_time=current_time,
                step=step,
                total_steps=total_steps,
                has_nan=has_nan,
                ds_info=ds_info,
                results_dir=results_dir,
                resolved_output=resolved_output,
                iwp_save_interval=iwp_save_interval,
                save_iwp_label=save_iwp_label,
                save_checkpoint=save_checkpoint,
                spec_pred_cpu_for_ckpt=spec_ckpt_np,
                save_as=save_as,
                stokes_cache=stokes_cache,
            )

            if postprocessor is not None:
                # Async submit (with backpressure; internally checks for previous task errors)
                postprocessor.submit(_postprocess_one_step, **postproc_kwargs)

                # Non-blocking: collect all completed results
                completed_metrics = postprocessor.collect_all()
                metrics = completed_metrics[-1] if completed_metrics else None
                for m in completed_metrics:
                    if 'post_time' in m and m['post_time'] is not None:
                        post_total += float(m['post_time'])
                        post_count += 1

                postfix = {}
                if metrics is not None:
                    postfix.update(
                        time=str(metrics['time']),
                        swh=f"{metrics['swh_rmse']:.3f}m",
                        mwd=f"{metrics['mwd_rmse']:.2f}°",
                        mwp=f"{metrics['mwp_rmse']:.3f}s",
                    )

                if eval_mode:
                    snapshot = postprocessor.get_snapshot()
                    avg_pre_s = (pre_total / max(pre_count, 1))
                    avg_infer_s = (infer_total / max(infer_count, 1))
                    avg_post_s = (post_total / max(post_count, 1)) if post_count > 0 else np.nan
                    postfix.update(
                        pre_s=f"{avg_pre_s:.2f}",
                        infer_s=f"{avg_infer_s:.2f}",
                        post_s=(f"{avg_post_s:.2f}" if post_count > 0 else "NA"),
                        q=f"{snapshot['outstanding']}/{snapshot['max_outstanding']}",
                        run=f"{snapshot['running']}/{num_workers}",
                    )

                    if step % 50 == 0 or step == total_steps - 1:
                        logger.info(
                            "[EVAL] step=%d/%d avg(s): pre=%.2f infer=%.2f post=%s | postproc outstanding=%d/%d running=%d/%d",
                            step,
                            total_steps,
                            avg_pre_s,
                            avg_infer_s,
                            f"{avg_post_s:.2f}" if post_count > 0 else "NA",
                            snapshot['outstanding'],
                            snapshot['max_outstanding'],
                            snapshot['running'],
                            num_workers,
                        )

                if postfix:
                    pbar.set_postfix(**postfix)
            else:
                # Serial fallback
                result = _postprocess_one_step(**postproc_kwargs)
                post_total += float(result.get('post_time', 0.0))
                post_count += 1

                postfix = dict(
                    time=str(result['time']),
                    swh=f"{result['swh_rmse']:.3f}m",
                    mwd=f"{result['mwd_rmse']:.2f}°",
                    mwp=f"{result['mwp_rmse']:.3f}s",
                )
                if eval_mode:
                    avg_pre_s = (pre_total / max(pre_count, 1))
                    avg_infer_s = (infer_total / max(infer_count, 1))
                    avg_post_s = (post_total / max(post_count, 1))
                    postfix.update(
                        pre_s=f"{avg_pre_s:.2f}",
                        infer_s=f"{avg_infer_s:.2f}",
                        post_s=f"{avg_post_s:.2f}",
                        q="0/0",
                        run="0/0",
                    )
                pbar.set_postfix(**postfix)

            # ---- F. Release intermediate tensors, keep only spec_next (GPU) ----
            del step_data, forcings, bathy, spec_label, mask_full, mask
            del boundary_condition, environments
            torch.cuda.empty_cache()

        # ---- Loop finished, wait for all post-processing to complete ----
        if postprocessor is not None:
            logger.info("Draining post-processing queue...")
            postprocessor.drain()
            # Collect results completed during drain to finalize post stats
            completed_metrics = postprocessor.collect_all()
            for m in completed_metrics:
                if 'post_time' in m and m['post_time'] is not None:
                    post_total += float(m['post_time'])
                    post_count += 1

    finally:
        # ---- Graceful cleanup ----
        if prefetcher is not None:
            prefetcher.close()
        if postprocessor is not None:
            postprocessor.shutdown()

    t_loop_end = time.perf_counter()
    elapsed = t_loop_end - t_loop_start

    logger.info("=" * 60)
    logger.info("E2E inference completed successfully!")
    logger.info(f"  Time range: {effective_start} → {effective_end}")
    logger.info(f"  Total steps: {total_steps}")
    logger.info(f"  Wall time : {elapsed:.1f}s ({elapsed / total_steps:.3f}s/step)")
    logger.info(f"  Pipeline  : prefetch={'ON' if enable_prefetch else 'OFF'}, "
                f"async={'ON' if enable_async else 'OFF'}, workers={num_workers}")
    if eval_mode:
        avg_pre_ms = (pre_total / max(pre_count, 1))
        avg_infer_ms = (infer_total / max(infer_count, 1))
        avg_post_ms = (post_total / max(post_count, 1)) if post_count > 0 else float('nan')
        logger.info("  [EVAL] Stage mean per-step time (s):")
        logger.info(f"    pre       : {avg_pre_ms:.3f}  (n={pre_count})")
        logger.info(f"    gpu_infer : {avg_infer_ms:.3f}  (n={infer_count})")
        if post_count > 0:
            logger.info(f"    post      : {avg_post_ms:.3f}  (n={post_count})")
        else:
            logger.info("    post      : N/A (no completed post step)")
    logger.info(f"  Results dir: {results_dir}")
    logger.info("=" * 60)

    # Remove file handler
    logging.getLogger().removeHandler(file_handler)
    file_handler.close()


# ============================================================================
# CLI entry point
# ============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='NeuralWave End-to-End Streaming Inference (Threaded Pipeline)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic run (full year, threaded pipeline)
  python inference_E2E_thread.py \\
    --spectrum-dir ../data/wave_spectrum_nc_2023 \\
    --wave-nc ../data/ERA5_2023_wave_global.nc \\
    --wind-nc ../data/ERA5_2023_wind_global.nc \\
    --start-date '2023-01-01 00:00:00' \\
    --end-date '2023-12-31 23:00:00' \\
    --config-file ./model_configs/model_unetParam_c5_sampling.gin \\
    --results-dir ./e2e_results/run1 \\
    --model-path ../saved_models/best_model.pth \\
    --compile --num-workers 2 --max-outstanding 4

  # Fallback to serial mode (same behavior as inference_E2E.py)
  python inference_E2E_thread.py ... --no-prefetch --no-async

  # Resume from checkpoint
  python inference_E2E_thread.py \\
    --checkpoint-ini-state ./e2e_results/run1/checkpoint_spectra/DWS_20230601_00.nc \\
    --end-date '2023-12-31 23:00:00' \\
    ...
        """,
    )

    # Source data
    parser.add_argument('--spectrum-dir', type=str, required=True,
                        help='Directory of spectrum files (GRIB or NC)')
    parser.add_argument('--wave-nc', type=str, required=True,
                        help='Path to ERA5 wave NetCDF')
    parser.add_argument('--wind-nc', type=str, required=True,
                        help='Path to ERA5 wind NetCDF')
    parser.add_argument('--start-date', type=str, required=True,
                        help="Start datetime, e.g. '2023-01-01 00:00:00'")
    parser.add_argument('--end-date', type=str, required=True,
                        help="End datetime, e.g. '2023-12-31 23:00:00'")

    # Model
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to trained model .pth')
    parser.add_argument('--config-file', type=str, required=True,
                        help='Path to gin config file')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Output directory for all results')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--compile', action='store_true',
                        help='Enable torch.compile')

    # Forcing normalization
    parser.add_argument('--rescale-forcings', action='store_true',
                        help='Normalize wind forcings')
    parser.add_argument('--norm-stats-path', type=str,
                        default='./data/data_validate_norm_stats.json')
    parser.add_argument('--input-norm-path', type=str, default=None,
                        help='Path to input normalization stats JSON')

    # E2E specific
    parser.add_argument('--checkpoint-time', type=str, default=None,
                        help="Comma-separated checkpoint timestamps, e.g. "
                             "'2023-01-31 00:00:00,2023-02-28 00:00:00'")
    parser.add_argument('--checkpoint-ini-state', type=str, default=None,
                        help='Path to checkpoint NC file to resume from')
    parser.add_argument('--iwp-save-interval', type=int, default=1,
                        help='Save IWP every N steps (default: 1 = every step)')
    parser.add_argument('--save-iwp-label', action='store_true',
                        help='Also save label IWP for comparison')
    parser.add_argument('--output-params', type=str, default=None,
                        help="Params to save, e.g. 'swh,mwd,mwp,stokes'")

    # Threading pipeline
    parser.add_argument('--num-workers', type=int, default=2,
                        help='Number of post-processing thread pool workers (default: 2)')
    parser.add_argument('--max-outstanding', type=int, default=4,
                        help='Max queued post-processing tasks for backpressure (default: 4)')
    parser.add_argument('--no-prefetch', action='store_true',
                        help='Disable data prefetch thread (fallback to sync loading)')
    parser.add_argument('--no-async', action='store_true',
                        help='Disable async post-processing (fallback to serial mode)')
    parser.add_argument('--eval', action='store_true',
                        help='Enable runtime eval monitor for pre/gpu/post timing and thread congestion')
    parser.add_argument('--save-as', type=str, default='nc', choices=['nc', 'npy'],
                        help="IWP save format: 'nc' (default) or 'npy' (lock-free, faster)")

    args = parser.parse_args()

    # Parse checkpoint times
    checkpoint_times_list = None
    if args.checkpoint_time:
        checkpoint_times_list = [t.strip() for t in args.checkpoint_time.split(',') if t.strip()]

    # Parse output params
    output_params_set = _parse_output_params(args.output_params)

    logger.info("Starting E2E streaming inference via CLI (threaded pipeline)")

    run_e2e_inference(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        model_path=args.model_path,
        config_file=args.config_file,
        results_dir=args.results_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        checkpoint_times=checkpoint_times_list,
        checkpoint_ini_state=args.checkpoint_ini_state,
        iwp_save_interval=args.iwp_save_interval,
        save_iwp_label=args.save_iwp_label,
        device_str=args.device,
        compile_model=args.compile,
        rescale_forcings=args.rescale_forcings,
        norm_stats_path=args.norm_stats_path,
        input_norm_path=args.input_norm_path,
        output_params=output_params_set,
        num_workers=args.num_workers,
        max_outstanding=args.max_outstanding,
        enable_prefetch=not args.no_prefetch,
        enable_async=not args.no_async,
        eval_mode=args.eval,
        save_as=args.save_as,
    )
