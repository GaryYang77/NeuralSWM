# -*- coding: utf-8 -*-
"""
End-to-End (E2E) Streaming Inference for NeuralWave — **Threaded Pipeline**

逐时间步流式推理：以 START_DATE（或 checkpoint）为起点逐小时自回归推进到 END_DATE，
每步仅保留 spec_next，按 CHECKPOINT_TIME 保存谱快照，按 IWP_SAVE_INTERVAL 保存积分参数，
内存从 O(L × W × H × D × F) 降至 O(W × H × D × F)。

**多线程优化 (相比 inference_E2E.py)**
  1. StepDataPrefetcher   – 后台线程预取下一步的 NC 数据（I/O 与 GPU 推理重叠）
  2. AsyncPostProcessor   – 线程池异步执行 RMSE/IWP 计算 + 文件保存（CPU 后处理与 GPU 推理重叠）
  3. Semaphore 背压控制   – 防止 GPU 产出速度远快于后处理导致内存膨胀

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
from utils.utils import calculate_wave_parameters, calculate_stokes_drift_vector_e2e
from dataset_source import StepWiseDataProvider

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

warnings.filterwarnings("ignore")

# 配置日志记录器
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# TF32 加速
torch.set_float32_matmul_precision('high')
torch.compiler.cudagraph_mark_step_begin()

# 屏蔽 cfgrib/eccodes 无关 WARNING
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

# 全局锁：串行化所有 HDF5/NetCDF I/O，防止多线程并发访问导致 segfault
# （HDF5 库默认非线程安全，除非编译时开启 --enable-threadsafe）
_nc_io_lock = threading.Lock()


# ============================================================================
# Directory setup
# ============================================================================

def setup_directories(results_dir: str):
    """创建所有必要的输出目录"""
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
# Model loading (kept from original)
# ============================================================================

def load_model(
    model_path: Optional[str],
    config_file: str,
    ds_info: Dict,
    device: torch.device,
    compile_model: bool = True,
) -> nn.Module:
    """加载模型、设置波浪环境并可选编译。"""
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
# RMSE helpers (kept from original)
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
# Output params helpers (kept from original)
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
    """保存 spec_next 到 {results_dir}/checkpoint_spectra/DWS_yyyymmdd_hh.nc

    Parameters
    ----------
    spec_data : torch.Tensor | np.ndarray
        可接受 GPU/CPU Tensor 或 numpy array，兼容同步/异步调用。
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
    """从 checkpoint NC 文件恢复 spec_next 和对应的时间戳。

    Returns
    -------
    spec_next : torch.Tensor  [1, W, H, D, F]
    timestamp : pd.Timestamp
    """
    ds = xr.open_dataset(checkpoint_path)
    spec_np = ds['spectrum'].values  # [W, H, D, F]

    # 从文件属性或文件名解析时间戳
    timestamp = None
    if 'timestamp' in ds.attrs:
        timestamp = pd.Timestamp(ds.attrs['timestamp'])
    ds.close()

    if timestamp is None:
        # 从文件名 DWS_yyyymmdd_hh.nc 解析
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
    """保存一步的积分参数到 IWP_yyyymmdd_hh.nc。

    params: dict with keys like 'swh', 'mwd', 'mwp', 'stokes_u', 'stokes_v'
            每个 value shape [W, H]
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


def _compute_iwp_single_step(
    spec: torch.Tensor,
    bathy: np.ndarray,
    ds_info: Dict,
    output_params_resolved: Optional[Set[str]],
) -> Dict[str, np.ndarray]:
    """对单步 spec [1, W, H, D, F] 计算积分参数，返回 {name: [W, H]}。"""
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
    """后台线程预取下一步的 NC 数据，使 I/O 与 GPU 推理重叠。

    用法::

        prefetcher = StepDataPrefetcher(provider, target_times)
        prefetcher.start()
        for step in range(len(target_times)):
            step_data = prefetcher.get()   # 阻塞至数据就绪
            ...  # GPU inference
        prefetcher.close()
    """

    def __init__(self, provider: StepWiseDataProvider, target_times: list):
        self._provider = provider
        self._times = list(target_times)
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[Exception] = None

    def start(self):
        """启动预取线程。"""
        self._thread = threading.Thread(target=self._run, daemon=True, name="Prefetcher")
        self._thread.start()

    def _run(self):
        """后台循环：依次加载每步数据放入队列。"""
        try:
            for ts in self._times:
                if self._stop_event.is_set():
                    break
                # 用 _nc_io_lock 保护 HDF5 读操作，防止与写线程并发导致 segfault
                with _nc_io_lock:
                    data = self._provider.load_step_data(ts)
                self._queue.put(data)
        except Exception as e:
            self._error = e
            logger.error(f"Prefetcher thread error: {e}", exc_info=True)
            # 放入 sentinel 以解除主线程阻塞
            self._queue.put(None)

    def get(self) -> Dict:
        """获取下一步预取数据（阻塞直到就绪）。"""
        data = self._queue.get()
        if data is None and self._error is not None:
            raise self._error
        return data

    def close(self):
        """安全终止预取线程。"""
        self._stop_event.set()
        # 清空队列以解除可能的 put() 阻塞
        try:
            while not self._queue.empty():
                self._queue.get_nowait()
        except queue.Empty:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)


class AsyncPostProcessor:
    """线程池异步后处理管理器：RMSE 计算 + IWP 计算 + 文件 I/O。

    通过 Semaphore 实现背压：当积压任务达到 max_outstanding 时
    submit() 会阻塞主线程，防止 GPU 推理速度远快于后处理导致内存膨胀。

    用法::

        pp = AsyncPostProcessor(max_workers=2, max_outstanding=4)
        ...
        pp.submit(fn, *args)          # 非阻塞（或受背压阻塞）
        metrics = pp.try_collect()    # 非阻塞获取已完成结果
        ...
        pp.drain()                    # 等待所有任务完成
        pp.shutdown()
    """

    def __init__(self, max_workers: int = 2, max_outstanding: int = 4):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="PostProc")
        self._semaphore = threading.Semaphore(max_outstanding)
        self._futures: list[Future] = []
        self._results_queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._first_error: Optional[BaseException] = None

    def submit(self, fn, *args, **kwargs):
        """提交一个后处理任务。受 semaphore 背压控制。"""
        # 先检查是否已有后处理任务出错，若有则立即向主线程抛出
        self._check_error()
        self._semaphore.acquire()  # 背压：若积压满则阻塞

        def _wrapped():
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
                self._semaphore.release()

        fut = self._pool.submit(_wrapped)
        with self._lock:
            self._futures.append(fut)

    def _check_error(self):
        """若任一后处理任务已失败，向调用者抛出异常。"""
        with self._lock:
            if self._first_error is not None:
                raise RuntimeError(
                    f"Post-processing thread failed: {self._first_error}"
                ) from self._first_error

    def try_collect(self) -> Optional[Dict]:
        """非阻塞获取最近一个已完成的后处理结果（用于 tqdm 显示）。"""
        latest = None
        try:
            while True:
                latest = self._results_queue.get_nowait()
        except queue.Empty:
            pass
        return latest

    def drain(self):
        """等待所有已提交任务完成，并传播异常。"""
        with self._lock:
            futs = list(self._futures)
        for f in futs:
            f.result()  # 若后处理出错，此处抛出
        # 最终检查一次
        self._check_error()

    def shutdown(self):
        """关闭线程池。"""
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
) -> Dict[str, Any]:
    """单步后处理（在后处理线程池中执行）。

    完成以下工作：
      1. calculate_wave_parameters → RMSE
      2. 按条件保存 IWP（prediction + optional label）
      3. 按条件保存 checkpoint spectrum
      4. 返回 RMSE 指标字典

    Returns
    -------
    dict : {step, time, swh_rmse, mwd_rmse, mwp_rmse, has_nan}
    """
    freq = ds_info['freq']
    theta = ds_info['theta']

    # --- RMSE ---
    pred_params = calculate_wave_parameters(spec_pred_np, freq, theta, use_dask=False)
    label_params = calculate_wave_parameters(spec_label_np, freq, theta, use_dask=False)

    mask_exp = mask_2d_np[np.newaxis, :, :]  # [1, W, H]

    swh_rmse, _, _ = _rmse_masked(pred_params['swh'], label_params['swh'], mask_exp)
    mwp_rmse, _, _ = _rmse_masked(pred_params['mwp'], label_params['mwp'], mask_exp)
    mwd_rmse, _, _ = _circular_rmse_deg_masked(pred_params['mwd'], label_params['mwd'], mask_exp)

    # --- 日志（每 100 步或最后一步）---
    if step % 100 == 0 or step == total_steps - 1:
        logger.info(f"Step {step}/{total_steps} | {current_time} | "
                    f"SWH_RMSE={swh_rmse:.3f}m  MWD_RMSE={mwd_rmse:.2f}°  MWP_RMSE={mwp_rmse:.3f}s"
                    f"{' [NaN!]' if has_nan else ''}")

    # --- Checkpoint spectrum save（用 _nc_io_lock 保护 NC 写操作）---
    if save_checkpoint and spec_pred_cpu_for_ckpt is not None:
        with _nc_io_lock:
            _save_checkpoint_spectrum(spec_pred_cpu_for_ckpt, current_time, ds_info, results_dir)

    # --- IWP save ---
    should_save_iwp = (iwp_save_interval > 0 and
                       (step % iwp_save_interval == 0 or step == total_steps - 1))
    if should_save_iwp and bathy_np is not None:
        # 复用已计算的 pred_params（swh, mwd, mwp），并按需补算 Stokes drift
        pred_iwp: Dict[str, np.ndarray] = {}
        for k, v in pred_params.items():
            pred_iwp[k] = np.squeeze(v, axis=0) if v.ndim > 2 else v

        compute_stokes = (resolved_output is None) or \
                         ('stokes_u' in resolved_output) or \
                         ('stokes_v' in resolved_output)
        if compute_stokes:
            depth_np = bathy_np[np.newaxis]
            stokes = calculate_stokes_drift_vector_e2e(
                spec_pred_np, freq, theta, depth_np, use_dask=False,
            )
            pred_iwp['stokes_u'] = np.squeeze(stokes['u_st'], axis=0)
            pred_iwp['stokes_v'] = np.squeeze(stokes['v_st'], axis=0)

        with _nc_io_lock:
            _save_iwp_nc(
                pred_iwp, mask_2d_np, current_time, ds_info,
                os.path.join(results_dir, "integral_parameters", "prediction"),
                resolved_output,
            )

        # Label IWP (optional)
        if save_iwp_label:
            label_iwp = _compute_iwp_single_step(
                torch.from_numpy(spec_label_np).float(), bathy_np, ds_info, resolved_output,
            )
            with _nc_io_lock:
                _save_iwp_nc(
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
    # ---- 多线程流水线新增参数 ----
    num_workers: int = 2,
    max_outstanding: int = 4,
    enable_prefetch: bool = True,
    enable_async: bool = True,
):
    """E2E 逐时间步流式推理主函数（多线程流水线版本）。

    从 start_date 到 end_date 逐小时自回归推理，每步仅保留 spec_next，
    按 checkpoint_times 保存谱快照，按 iwp_save_interval 保存积分参数。

    多线程架构::

        Prefetch Thread  : [Load_0][Load_1]          [Load_2]          ...
        Main Thread (GPU):        [Infer_0][d2h]     [Infer_1][d2h]   ...
        PostProc Pool    :                  [RMSE+IWP+Save_0] [RMSE+IWP+Save_1] ...

    Parameters (新增)
    ----------
    num_workers : int
        后处理线程池 worker 数量（默认 2）
    max_outstanding : int
        最大排队后处理任务数，用于背压控制（默认 4）
    enable_prefetch : bool
        是否启用数据预取线程（False 则回退为主线程同步加载）
    enable_async : bool
        是否启用异步后处理（False 则回退为串行后处理）
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # 1. 创建输出目录
    setup_directories(results_dir)

    # 2. 添加文件日志 handler，持久化到 {results_dir}/logs/
    log_file = os.path.join(results_dir, "logs", f"e2e_inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)
    logger.info(f"Log file: {log_file}")

    # 3. 实例化 StepWiseDataProvider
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

    # 4. 加载模型
    model = load_model(model_path, config_file, ds_info, device, compile_model=compile_model)

    input_norm = None
    if input_norm_path:
        if os.path.exists(input_norm_path):
            input_norm = load_input_norm(input_norm_path, device)
            logger.info(f"Loaded input normalization stats from {input_norm_path}")
        else:
            logger.warning(f"Input normalization file not found: {input_norm_path}")

    # 5. 解析 output_params
    resolved_output = _resolve_output_params(output_params)

    # 6. 构建时间轴
    effective_start = pd.Timestamp(start_date)
    effective_end = pd.Timestamp(end_date)

    # 7. 获取初始场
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

    # 8. 解析 checkpoint times → set of pd.Timestamp
    ckpt_set: set = set()
    if checkpoint_times:
        for t in checkpoint_times:
            ckpt_set.add(pd.Timestamp(t.strip()))
        logger.info(f"Checkpoint times ({len(ckpt_set)}): {sorted(ckpt_set)}")

    # 9. 主推理循环（多线程流水线）
    spec_next = spec_next.to(device)
    target_times = time_steps[1:]  # 去掉初始时间

    # ---- 初始化 Prefetcher ----
    prefetcher: Optional[StepDataPrefetcher] = None
    if enable_prefetch:
        prefetcher = StepDataPrefetcher(provider, target_times)
        prefetcher.start()
        logger.info(f"Prefetch thread started (queue_size=1)")

    # ---- 初始化 AsyncPostProcessor ----
    postprocessor: Optional[AsyncPostProcessor] = None
    if enable_async:
        postprocessor = AsyncPostProcessor(max_workers=num_workers, max_outstanding=max_outstanding)
        logger.info(f"Async post-processor started (workers={num_workers}, max_outstanding={max_outstanding})")

    logger.info(f"Pipeline mode: prefetch={'ON' if enable_prefetch else 'OFF'}, "
                f"async_postproc={'ON' if enable_async else 'OFF'}")

    t_loop_start = time.perf_counter()

    try:
        pbar = tqdm(range(total_steps), desc="E2E Inference", unit="step")
        for step in pbar:
            current_time = target_times[step]

            # ---- A. 获取数据（预取 or 同步）----
            if prefetcher is not None:
                step_data = prefetcher.get()
            else:
                # 同步加载（无预取时仍需加锁以防与异步后处理的 NC 写冲突）
                if enable_async:
                    with _nc_io_lock:
                        step_data = provider.load_step_data(current_time)
                else:
                    step_data = provider.load_step_data(current_time)

            forcings = step_data['forcings']      # [1, 1, W, H, 3]
            bathy = step_data['bathy']            # [1, 1, W, H]
            spec_label = step_data['spec_label']  # [1, 1, W, H, D, F]
            mask_full = step_data['mask']         # [1, 1, W, H, 1]

            # ---- B. GPU 推理 ----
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

            # ---- C. NaN 检查 + 快速 D2H 拷贝 ----
            has_nan = torch.isnan(spec_next).any().item()
            if has_nan:
                logger.warning(f"Step {step} ({current_time}): NaN detected in spec_next!")

            spec_next_cpu = spec_next.detach().cpu()

            # ---- D. 准备后处理所需的 numpy 数据（全在主线程，避免线程安全问题）----
            spec_pred_np = spec_next_cpu.numpy().copy()    # [1, W, H, D, F] — copy 确保独立
            spec_label_np = spec_label[:, 0].numpy().copy()  # [1, W, H, D, F]
            mask_2d_np = mask_full.squeeze(-1).squeeze(1).squeeze(0).numpy().copy()  # [W, H]

            # bathy 仅在需要保存 IWP 时提取
            should_save_iwp = (iwp_save_interval > 0 and
                               (step % iwp_save_interval == 0 or step == total_steps - 1))
            bathy_np = bathy[:, 0].squeeze(0).numpy().copy() if should_save_iwp else None

            # checkpoint 谱数据（numpy，避免后处理线程持有 GPU tensor）
            save_checkpoint = (current_time in ckpt_set)
            spec_ckpt_np = spec_pred_np if save_checkpoint else None

            # ---- E. 提交后处理（异步 or 同步）----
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
            )

            if postprocessor is not None:
                # 异步提交（受背压控制；内部会检查之前任务是否出错）
                postprocessor.submit(_postprocess_one_step, **postproc_kwargs)

                # 非阻塞收集 tqdm 指标（显示最近一个已完成步的 RMSE）
                metrics = postprocessor.try_collect()
                if metrics is not None:
                    pbar.set_postfix(
                        time=str(metrics['time']),
                        swh=f"{metrics['swh_rmse']:.3f}m",
                        mwd=f"{metrics['mwd_rmse']:.2f}°",
                        mwp=f"{metrics['mwp_rmse']:.3f}s",
                    )
            else:
                # 串行回退
                result = _postprocess_one_step(**postproc_kwargs)
                pbar.set_postfix(
                    time=str(result['time']),
                    swh=f"{result['swh_rmse']:.3f}m",
                    mwd=f"{result['mwd_rmse']:.2f}°",
                    mwp=f"{result['mwp_rmse']:.3f}s",
                )

            # ---- F. 释放中间张量，仅保留 spec_next (GPU) ----
            del step_data, forcings, bathy, spec_label, mask_full, mask
            del boundary_condition, environments
            torch.cuda.empty_cache()

        # ---- 循环结束，等待所有后处理完成 ----
        if postprocessor is not None:
            logger.info("Draining post-processing queue...")
            postprocessor.drain()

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
    logger.info(f"  Results dir: {results_dir}")
    logger.info("=" * 60)

    # 移除文件 handler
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
        # 多线程参数
        num_workers=args.num_workers,
        max_outstanding=args.max_outstanding,
        enable_prefetch=not args.no_prefetch,
        enable_async=not args.no_async,
    )
