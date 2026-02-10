# -*- coding: utf-8 -*-
"""
End-to-End (E2E) Streaming Inference for NeuralWave

逐时间步流式推理：以 START_DATE（或 checkpoint）为起点逐小时自回归推进到 END_DATE，
每步仅保留 spec_next，按 CHECKPOINT_TIME 保存谱快照，按 IWP_SAVE_INTERVAL 保存积分参数，
内存从 O(L × W × H × D × F) 降至 O(W × H × D × F)。

@author: Yang
"""

import os
import re
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.compiler
from tqdm import tqdm
import pandas as pd
from typing import List, Optional, Dict, Set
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
    spec_next: torch.Tensor,
    timestamp: pd.Timestamp,
    ds_info: Dict,
    results_dir: str,
):
    """保存 spec_next 到 {results_dir}/checkpoint_spectra/DWS_yyyymmdd_hh.nc"""
    spec_np = spec_next.detach().cpu().numpy()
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
):
    """E2E 逐时间步流式推理主函数。

    从 start_date 到 end_date 逐小时自回归推理，每步仅保留 spec_next，
    按 checkpoint_times 保存谱快照，按 iwp_save_interval 保存积分参数。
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

    # 9. 主推理循环
    spec_next = spec_next.to(device)

    pbar = tqdm(range(total_steps), desc="E2E Inference", unit="step")
    for step in pbar:
        current_time = time_steps[step + 1]  # target time for this step

        # ---- Load single-step data ----
        step_data = provider.load_step_data(current_time)
        forcings = step_data['forcings']      # [1, 1, W, H, 3]
        bathy = step_data['bathy']            # [1, 1, W, H]
        spec_label = step_data['spec_label']  # [1, 1, W, H, D, F]
        mask_full = step_data['mask']         # [1, 1, W, H, 1]

        # ---- 单步推理（与 run_model_inference 完全一致）----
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

        # ---- NaN stability check ----
        has_nan = torch.isnan(spec_next).any().item()
        if has_nan:
            logger.warning(f"Step {step} ({current_time}): NaN detected in spec_next!")

        # ---- tqdm RMSE display ----
        spec_next_cpu = spec_next.detach().cpu()
        spec_label_np = spec_label[:, 0].numpy()  # [1, W, H, D, F]
        spec_pred_np = spec_next_cpu.numpy()       # [1, W, H, D, F]

        pred_params_step = calculate_wave_parameters(spec_pred_np, ds_info['freq'], ds_info['theta'], use_dask=False)
        label_params_step = calculate_wave_parameters(spec_label_np, ds_info['freq'], ds_info['theta'], use_dask=False)

        mask_2d_np = mask_full.squeeze(-1).squeeze(1).squeeze(0).numpy()  # [W, H]
        mask_exp = mask_2d_np[np.newaxis, :, :]  # [1, W, H]

        swh_rmse, _, _ = _rmse_masked(pred_params_step['swh'], label_params_step['swh'], mask_exp)
        mwp_rmse, _, _ = _rmse_masked(pred_params_step['mwp'], label_params_step['mwp'], mask_exp)
        mwd_rmse, _, _ = _circular_rmse_deg_masked(pred_params_step['mwd'], label_params_step['mwd'], mask_exp)

        pbar.set_postfix(
            time=str(current_time),
            swh=f"{swh_rmse:.3f}m",
            mwd=f"{mwd_rmse:.2f}°",
            mwp=f"{mwp_rmse:.3f}s",
        )

        # 每 100 步或最后一步写入日志文件
        if step % 100 == 0 or step == total_steps - 1:
            logger.info(f"Step {step}/{total_steps} | {current_time} | "
                        f"SWH_RMSE={swh_rmse:.3f}m  MWD_RMSE={mwd_rmse:.2f}°  MWP_RMSE={mwp_rmse:.3f}s"
                        f"{' [NaN!]' if has_nan else ''}")

        # ---- Checkpoint spectrum save ----
        if current_time in ckpt_set:
            _save_checkpoint_spectrum(spec_next, current_time, ds_info, results_dir)

        # ---- IWP save ----
        if iwp_save_interval > 0 and (step % iwp_save_interval == 0 or step == total_steps - 1):
            bathy_np = bathy[:, 0].squeeze(0).numpy()  # [W, H]

            # Prediction IWP
            pred_iwp = _compute_iwp_single_step(spec_next_cpu, bathy_np, ds_info, resolved_output)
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
                _save_iwp_nc(
                    label_iwp, mask_2d_np, current_time, ds_info,
                    os.path.join(results_dir, "integral_parameters", "label"),
                    resolved_output,
                )

        # ---- 释放中间张量，仅保留 spec_next ----
        del step_data, forcings, bathy, spec_label, mask_full, mask, boundary_condition, environments
        del spec_label_np, spec_pred_np, pred_params_step, label_params_step
        torch.cuda.empty_cache()

    logger.info("=" * 60)
    logger.info("E2E inference completed successfully!")
    logger.info(f"  Time range: {effective_start} → {effective_end}")
    logger.info(f"  Total steps: {total_steps}")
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
        description='NeuralWave End-to-End Streaming Inference',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic run (full year, no checkpoint)
  python inference_E2E.py \\
    --spectrum-dir ../data/wave_spectrum_nc_2023 \\
    --wave-nc ../data/ERA5_2023_wave_global.nc \\
    --wind-nc ../data/ERA5_2023_wind_global.nc \\
    --start-date '2023-01-01 00:00:00' \\
    --end-date '2023-12-31 23:00:00' \\
    --config-file ./model_configs/model_unetParam_c5_sampling.gin \\
    --results-dir ./e2e_results/run1 \\
    --model-path ../saved_models/best_model.pth \\
    --compile

  # Resume from checkpoint
  python inference_E2E.py \\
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

    args = parser.parse_args()

    # Parse checkpoint times
    checkpoint_times_list = None
    if args.checkpoint_time:
        checkpoint_times_list = [t.strip() for t in args.checkpoint_time.split(',') if t.strip()]

    # Parse output params
    output_params_set = _parse_output_params(args.output_params)

    logger.info("Starting E2E streaming inference via CLI")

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
    )
