# -*- coding: utf-8 -*-
"""
Created on Wed Jul 24 15:24:47 2025

@author: Yang
"""

import os
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.compiler
from tqdm import tqdm
import pandas as pd
from typing import List, Optional, Dict
import logging
from datetime import datetime
import gin
import argparse
import json

from neuralwave import NeuralWave
from utils.utils import calculate_wave_parameters
from visualization import (create_comprehensive_visualization_from_params, 
                           create_overall_visualizations)

# 配置日志记录器
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 为配备 Tensor Cores 的 GPU 开启 TF32 加速，以获得更好的性能
torch.set_float32_matmul_precision('high')
torch.compiler.cudagraph_mark_step_begin()

def setup_directories(results_dir: str):
    """创建所有必要的输出目录"""
    logger.info(f"Setting up results directory at: {results_dir}")
    for subdir in ["integral_parameters", "sample_spectra", "visualizations", "metrics", "logs"]:
        os.makedirs(os.path.join(results_dir, subdir), exist_ok=True)

def load_dataset_info(data_path: str) -> Dict:
    """从数据文件中加载维度、坐标等元数据"""
    logger.info(f"Loading dataset info from: {data_path}")
    with xr.open_dataset(data_path) as ds:
        info = {
            'lon': ds['lon'].values,
            'lat': ds['lat'].values,
            'theta': ds['directionNumber'].values,
            'freq': ds['frequencyNumber'].values,
            'num_sequences': ds.dims['batch']
        }
    logger.info(f"  - Total samples found: {info['num_sequences']}")
    return info

def load_model(model_path: str, config_file: str, ds_info: Dict, device: torch.device, compile_model: bool = True) -> nn.Module:
    """加载、配置并可选择性编译模型"""
    logger.info(f"Loading gin config from {config_file}")
    gin.clear_config()
    gin.parse_config_file(config_file)
    
    logger.info("Initializing model...")
    model = NeuralWave()
    model.set_wave_environment(
        lon=torch.tensor(ds_info['lon'], dtype=torch.float32, device=device),
        lat=torch.tensor(ds_info['lat'], dtype=torch.float32, device=device),
        theta=torch.tensor(((180 - ds_info['theta']) % 360) * torch.pi / 180.0, dtype=torch.float32, device=device),
        freq=torch.tensor(ds_info['freq'], dtype=torch.float32, device=device)
    )
    model.to(device)
    model.eval()

    if compile_model:
        logger.info("Compiling model for inference optimization...")
        # 编译模型以进行推理优化
        # fullgraph=False 提供了更强的鲁棒性，避免了某些CUDA Graph的极端情况
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
        logger.info("Model loaded and compiled successfully.")
    else:
        logger.info("Model loaded successfully (compilation disabled).")

    logger.info(f"Loading model weights from {model_path}")
    if model_path is not None:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)

    return model

def run_model_inference(
    model: nn.Module, 
    batch_data: Dict, 
    lead_time: int,
    use_compile: bool = True
) -> torch.Tensor:
    """对单个批次执行自回归推理"""
    spec_ini = batch_data['spec_ini']
    forcings = batch_data['forcings']
    bathy = batch_data['bathy']
    spec_label = batch_data['spec_label']
    mask_full = batch_data['mask']
    
    spec_output_rollout = torch.zeros_like(spec_label, device=spec_ini.device)
    spec_next = spec_ini

    for step in range(lead_time):
        environments = {
            'depth': bathy[:, step].squeeze(-1),
            'bathymetry': forcings[:, step, :, :, 0],
            'wind_u': forcings[:, step, :, :, 1],
            'wind_v': forcings[:, step, :, :, 2],
        }
        
        boundary_condition = spec_label[:, step].clone()
        boundary_condition[:, 1:-1, 1:-1] = 0
        mask = mask_full.squeeze(-1).squeeze(1).clone()
        mask[boundary_condition.sum(dim=(-2,-1)) > 0] = 0

        # 只有在使用编译时才标记CUDAGraph步骤
        if use_compile:
            torch.compiler.cudagraph_mark_step_begin()
       
        spec_next = model(
            spectra=spec_next.clone(),
            environments=environments,
            mask=mask,
            boundary_condition=boundary_condition
        )
        spec_output_rollout[:, step] = spec_next
        
    return spec_output_rollout

def save_results_and_visualize(
    params_list: List[Dict], 
    results_dir: str, 
    ds_info: Dict, 
    lead_time: int, 
    model_path: str,
    save_sample_results: bool = False,
    create_viz_for_samples: Optional[List[int]] = None
):
    """保存积分参数、聚合指标并触发所有可视化"""
    logger.info("Saving integral parameters and calculating metrics...")
    
    # 合并所有批次的数据
    all_indices = []
    all_pred_params = {'swh': [], 'mwd': [], 'mwp': []}
    all_label_params = {'swh': [], 'mwd': [], 'mwp': []}
    all_masks = []
    all_actual_times = []
    all_forcings = []

    for batch_params in params_list:
        all_indices.extend(batch_params['indices'])
        for param in ['swh', 'mwd', 'mwp']:
            all_pred_params[param].append(batch_params['predictions'][param])
            all_label_params[param].append(batch_params['labels'][param])
        all_masks.append(batch_params['mask'])
        all_actual_times.append(batch_params['actual_times'])
        all_forcings.append(batch_params['forcings'])

    for param in ['swh', 'mwd', 'mwp']:
        all_pred_params[param] = np.concatenate(all_pred_params[param], axis=0)
        all_label_params[param] = np.concatenate(all_label_params[param], axis=0)
    all_masks = np.concatenate(all_masks, axis=0)
    all_actual_times = np.concatenate(all_actual_times, axis=0)
    all_forcings = np.concatenate(all_forcings, axis=0)  # 合并强迫场数据

    # 创建 xarray Dataset
    coords = {'sample': all_indices, 'time_step': range(lead_time), 'lon': ds_info['lon'], 'lat': ds_info['lat']}
    data_vars = {}
    for param in ['swh', 'mwd', 'mwp']:
        data_vars[f'{param}_pred'] = (('sample', 'time_step', 'lon', 'lat'), all_pred_params[param])
        data_vars[f'{param}_true'] = (('sample', 'time_step', 'lon', 'lat'), all_label_params[param])
    data_vars['mask'] = (('sample', 'lon', 'lat'), all_masks.squeeze(-1))
    data_vars['actual_time'] = (('sample', 'time_step'), all_actual_times)

    # 保存 NetCDF 文件
    if save_sample_results:
        ds = xr.Dataset(data_vars, coords=coords)
        ds.attrs['description'] = 'Wave integral parameters from neural wave model inference'
        ds.attrs['created'] = datetime.now().isoformat()
        ds.attrs['model_path'] = model_path if model_path else 'N/A'
        output_path = os.path.join(results_dir, "integral_parameters", "wave_parameters.nc")
        ds.to_netcdf(output_path)
        logger.info(f"Integral parameters saved to {output_path}")

    # 整体性能图表的可视化
    create_overall_visualizations(all_pred_params, all_label_params, all_masks, results_dir, lead_time, logger)

    # 为指定的 interesting_samples 创建详细的逐帧对比图
    if create_viz_for_samples:
        logger.info(f"Creating detailed visualizations for specific samples: {create_viz_for_samples}")
        viz_dir = os.path.join(results_dir, "visualizations")
        
        # 筛选出需要可视化的样本在数据集中的索引位置
        # sample_to_vis_indices = [idx for idx, s_idx in enumerate(all_indices) if s_idx in create_viz_for_samples]

        # 直接提供索引位置
        sample_to_vis_indices = create_viz_for_samples

        for var in ['swh', 'mwd', 'mwp']:
            var_dir = os.path.join(viz_dir, var)
            os.makedirs(var_dir, exist_ok=True)
            
            for ds_idx in sample_to_vis_indices:
                original_sample_idx = all_indices[ds_idx]
                sample_var_dir = os.path.join(var_dir, f"sample_{original_sample_idx:06d}")
                os.makedirs(sample_var_dir, exist_ok=True)

                sample_times = all_actual_times[ds_idx]
                
                # 直接使用已经收集好的强迫场数据
                # sample_forcings = all_forcings[ds_idx:ds_idx+1]  # [1, L, W, H, C]

                create_comprehensive_visualization_from_params(
                    pred_params_dict=all_pred_params,
                    label_params_dict=all_label_params,
                    masks=np.broadcast_to(all_masks.squeeze(-1)[:,None,:,:], all_pred_params['swh'].shape),
                    target_var=var, 
                    sample_idx=ds_idx, # 函数需要的是在数组中的索引
                    save_dir=sample_var_dir,
                    lon=ds_info['lon'], 
                    lat=ds_info['lat'],
                    times=sample_times,
                    forcings=all_forcings
                )
                logger.info(f"Created visualization for {var} sample {original_sample_idx}")

def save_sample_spectra(
    sample_idx: int,
    predictions: np.ndarray,
    spec_label: np.ndarray,
    forcings: np.ndarray,
    bathy: np.ndarray,
    mask: np.ndarray,
    actual_times: np.ndarray,
    ds_info: Dict,
    results_dir: str
):
    """
    保存单个样本的完整谱数据到NetCDF文件
    
    Args:
        sample_idx: 样本索引
        predictions: 预测的波浪谱 [lead_time, lon, lat, direction, frequency]
        spec_label: 真实的波浪谱 [lead_time, lon, lat, direction, frequency]
        forcings: 强迫场数据 [lead_time, lon, lat, forcing_type]
        bathy: 水深数据 [lead_time, lon, lat]
        mask: 掩码数据 [lon, lat]
        actual_times: 实际时间序列 [lead_time]
        ds_info: 数据集信息字典
        results_dir: 结果保存目录
    """
    # 创建样本数据集
    coords = {
        'time_step': range(len(actual_times)),
        'lon': ds_info['lon'],
        'lat': ds_info['lat'],
        'direction': ds_info['theta'],
        'frequency': ds_info['freq']
    }
    
    data_vars = {
        'spectrum_pred': (('time_step', 'lon', 'lat', 'direction', 'frequency'), predictions),
        'spectrum_true': (('time_step', 'lon', 'lat', 'direction', 'frequency'), spec_label),
        'forcings': (('time_step', 'lon', 'lat', 'forcing_type'), forcings),
        'bathymetry': (('time_step', 'lon', 'lat'), bathy),
        'mask': (('lon', 'lat'), mask),
        'actual_time': (('time_step',), actual_times)
    }
    
    sample_ds = xr.Dataset(data_vars, coords=coords)
    sample_ds.attrs['sample_index'] = sample_idx
    sample_ds.attrs['description'] = f'Detailed wave spectra for sample {sample_idx}'
    sample_ds.attrs['created'] = datetime.now().isoformat()
    
    # 保存
    output_path = os.path.join(results_dir, "sample_spectra", f"sample_{sample_idx:06d}.nc")
    sample_ds.to_netcdf(output_path)
    
    logger.info(f"Sample {sample_idx} spectra saved to {output_path}")

def _denormalize_forcings(forcings, norm_factors):
    """反归一化强迫场数据"""
    if norm_factors is None:
        return forcings
    
    # forcings shape: [B, lead_time, W, H, 3] where 3 = [bathymetry, wind_u, wind_v]
    forcings_denorm = forcings.copy()
    forcings_denorm[:, :, :, :, 0] = (forcings[:, :, :, :, 0] - norm_factors['spectrum']['norm_mean']) / norm_factors['spectrum']['norm_std'] * norm_factors['bathymetry']['norm_std'] + norm_factors['bathymetry']['norm_mean']
    forcings_denorm[:, :, :, :, 1] = (forcings[:, :, :, :, 1] - norm_factors['spectrum']['norm_mean']) / norm_factors['spectrum']['norm_std'] * norm_factors['u_wind']['norm_std'] + norm_factors['u_wind']['norm_mean']
    forcings_denorm[:, :, :, :, 2] = (forcings[:, :, :, :, 2] - norm_factors['spectrum']['norm_mean']) / norm_factors['spectrum']['norm_std'] * norm_factors['v_wind']['norm_std'] + norm_factors['v_wind']['norm_mean']
    
    return forcings_denorm

# --- Added: quick RMSE helpers ---
def _rmse_masked(pred: np.ndarray, label: np.ndarray, mask: np.ndarray):
    """
    Compute RMSE with mask applied. Returns (rmse, sum_squared_error, n_samples).
    pred/label: [B, L, W, H], mask: broadcastable to pred shape (bool)
    """
    # Align mask shape and ensure boolean
    m = mask.astype(bool)
    # Remove NaNs
    valid = m & (~np.isnan(pred)) & (~np.isnan(label))
    n = int(valid.sum())
    if n == 0:
        return np.nan, 0.0, 0
    se = (pred[valid] - label[valid]) ** 2
    return float(np.sqrt(se.mean())), float(se.sum()), n

def _circular_rmse_deg_masked(pred_deg: np.ndarray, label_deg: np.ndarray, mask: np.ndarray):
    """
    Circular RMSE in degrees using vector method, with mask. Returns (rmse, sum_squared_error, n_samples).
    """
    m = mask.astype(bool)
    # Convert to radians
    pr = np.deg2rad(pred_deg)
    lr = np.deg2rad(label_deg)
    # Unit vectors
    px, py = np.cos(pr), np.sin(pr)
    lx, ly = np.cos(lr), np.sin(lr)
    cos_d = np.clip(px * lx + py * ly, -1.0, 1.0)
    delta_deg = np.rad2deg(np.arccos(cos_d))
    valid = m & (~np.isnan(delta_deg))
    n = int(valid.sum())
    if n == 0:
        return np.nan, 0.0, 0
    se = (delta_deg[valid]) ** 2
    return float(np.sqrt(se.mean())), float(se.sum()), n
# --- end added helpers ---

def run_inference(
    data_path: str,
    model_path: str,
    config_file: str,
    results_dir: str,
    batch_size: int,
    lead_time: int,
    sample_indices: Optional[List[int]] = None,
    create_viz_for_samples: Optional[List[int]] = None,
    save_spectra_samples: Optional[List[int]] = None,
    device_str: str = "cuda:0",
    compile_model: bool = True,
    save_sample_results: bool = False,
    rescale_forcings: bool = True,
    norm_stats_path: str = "./data/data_validate_norm_stats.json"
):
    """
    主推理流程函数
    
    Args:
        data_path: 数据文件路径
        model_path: 模型权重文件路径
        config_file: gin配置文件路径
        results_dir: 结果保存目录
        batch_size: 批处理大小
        lead_time: 预测时长
        sample_indices: 要处理的样本索引列表
        create_viz_for_samples: 需要创建详细可视化的样本索引列表
        save_spectra_samples: 需要保存完整谱数据的样本索引列表
        device_str: 设备字符串
        compile_model: 是否编译模型以优化推理性能
        save_sample_results: 是否保存样本结果
        rescale_forcings: 是否使用已归一化的强迫场数据
        norm_stats_path: 归一化统计信息文件路径
    """
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Model compilation: {'Enabled' if compile_model else 'Disabled'}")
    logger.info(f"Rescale forcings: {rescale_forcings}")
    
    # 加载归一化统计信息（如果需要反归一化）
    norm_factors = None
    if not rescale_forcings:
        try:
            with open(norm_stats_path, 'r') as f:
                norm_factors = json.load(f)
            logger.info(f"Loaded normalization statistics from {norm_stats_path}")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"Could not load normalization stats from {norm_stats_path}: {e}")
            logger.warning("Using raw normalized values instead.")
            norm_factors = None
    
    setup_directories(results_dir)
    ds_info = load_dataset_info(data_path)
    model = load_model(model_path, config_file, ds_info, device, compile_model=compile_model)

    if sample_indices is None:
        num_sequences = ds_info['num_sequences'] - lead_time
        sample_indices = list(range(num_sequences))
    
    logger.info(f"Starting batch inference for {len(sample_indices)} samples")
    ds = xr.open_dataset(data_path)

    batch_times = ds['batch'].values
    # 创建对应的时间序列
    actual_times = []
    for start_idx in sample_indices:
        # 预测时间从 start_idx+1 到 start_idx+lead_time
        pred_times = batch_times[start_idx + 1:start_idx + 1 + lead_time]
        actual_times.append(pred_times)
    
    integral_params_list = []
    pbar = tqdm(range(0, len(sample_indices), batch_size), desc="Inference Batches")
    for i in pbar:
        batch_indices = sample_indices[i:i + batch_size]
        actual_times_batch = actual_times[i:i + batch_size]
        
        # 直接从 xarray 加载批次数据
        spec_ini_np = ds['wave_spectrum'].isel(batch=batch_indices).values
        forcings_np = np.stack([ds['forcings'].isel(batch=slice(idx, idx + lead_time)).values for idx in batch_indices])
        bathy_np = np.stack([ds['bathy'].isel(batch=slice(idx, idx + lead_time)).values for idx in batch_indices])
        spec_label_np = np.stack([ds['wave_spectrum'].isel(batch=slice(idx + 1, idx + 1 + lead_time)).values for idx in batch_indices])
        mask_np = ds['mask'].isel(batch=batch_indices).values

        # 如果需要反归一化强迫场数据
        if not rescale_forcings:
            forcings_np = _denormalize_forcings(forcings_np, norm_factors)

        batch_data = {
            'spec_ini': torch.from_numpy(np.nan_to_num(spec_ini_np)).float().to(device),
            'forcings': torch.from_numpy(forcings_np).float().to(device),
            'bathy': torch.from_numpy(bathy_np).float().to(device),
            'spec_label': torch.from_numpy(np.nan_to_num(spec_label_np)).float().to(device),
            'mask': torch.from_numpy(mask_np).bool().to(device)
        }
        
        # 模型推理
        with torch.no_grad():
            predictions = run_model_inference(model, batch_data, lead_time, use_compile=compile_model)
        
        # 计算积分参数
        pred_params = calculate_wave_parameters(predictions.cpu().numpy(), freq=ds_info['freq'], theta=ds_info['theta'])
        label_params = calculate_wave_parameters(batch_data['spec_label'].cpu().numpy(), freq=ds_info['freq'], theta=ds_info['theta'])

        # --- Added: per-batch RMSE (masked) and live pbar display ---
        mask_np = batch_data['mask'].cpu().numpy()
        # squeeze trailing channel if exists; ensure shape [B, W, H]
        if mask_np.ndim == 4:
            mask_2d = np.squeeze(mask_np, axis=-1)
        else:
            mask_2d = mask_np
        # expand to [B, L, W, H]
        mask_exp = np.broadcast_to(mask_2d[:, None, :, :], pred_params['swh'].shape)

        swh_rmse, _, _ = _rmse_masked(pred_params['swh'], label_params['swh'], mask_exp)
        mwp_rmse, _, _ = _rmse_masked(pred_params['mwp'], label_params['mwp'], mask_exp)
        mwd_rmse, _, _ = _circular_rmse_deg_masked(pred_params['mwd'], label_params['mwd'], mask_exp)

        # show batch RMSEs on progress bar
        pbar.set_postfix(swh_rmse=f"{swh_rmse:.3f}m", mwd_rmse=f"{mwd_rmse:.2f}°", mwp_rmse=f"{mwp_rmse:.3f}s")
        # --- end added ---

        # 保存感兴趣样本的完整谱数据
        if save_spectra_samples:
            predictions_np = predictions.cpu().numpy()
            spec_label_np = batch_data['spec_label'].cpu().numpy()
            forcings_np = batch_data['forcings'].cpu().numpy()
            bathy_np = batch_data['bathy'].cpu().numpy()
            mask_np = batch_data['mask'].cpu().numpy()
            
            for j, sample_idx in enumerate(batch_indices):
                if sample_idx in save_spectra_samples:
                    save_sample_spectra(
                        sample_idx=sample_idx,
                        predictions=predictions_np[j],
                        spec_label=spec_label_np[j],
                        forcings=forcings_np[j],
                        bathy=bathy_np[j].squeeze(-1),
                        mask=mask_np[j].squeeze(-1),
                        actual_times=actual_times_batch[j],
                        ds_info=ds_info,
                        results_dir=results_dir
                    )

        integral_params_list.append({
            'indices': batch_indices,
            'predictions': pred_params,
            'labels': label_params,
            'mask': batch_data['mask'].cpu().numpy(),
            'actual_times': actual_times_batch,
            'forcings': batch_data['forcings'].cpu().numpy()  # 添加强迫场数据
        })
    
    ds.close()
    
    # 保存所有结果并生成可视化
    save_results_and_visualize(
        params_list=integral_params_list,
        results_dir=results_dir,
        ds_info=ds_info,
        lead_time=lead_time,
        model_path=model_path,
        save_sample_results=save_sample_results,
        create_viz_for_samples=create_viz_for_samples
    )
        
    logger.info("Inference finished successfully!")


def parse_args():
    """Parse command line arguments for inference configuration"""
    parser = argparse.ArgumentParser(description='Neural Wave Model Inference')
    
    # Data and model paths
    parser.add_argument('--data-path', type=str, required=True,
                       help='Path to validation/test data file (.nc)')
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to trained model weights (.pth). If None, uses random weights')
    parser.add_argument('--config-file', type=str, required=True,
                       help='Path to gin configuration file')
    parser.add_argument('--results-dir', type=str, required=True,
                       help='Directory to save inference results')
    
    # Inference parameters
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for inference')
    parser.add_argument('--lead-time', type=int, default=48,
                       help='Lead time for prediction')
    parser.add_argument('--device', type=str, default="cuda:0",
                       help='Device to use for inference (e.g., cuda:0, cpu)')
    
    # Sample selection
    parser.add_argument('--sample-indices', type=str, default=None,
                       help='Sample indices to process. Format: "start:end:step" or comma-separated list')
    parser.add_argument('--viz-samples', type=str, default=None,
                       help='Sample indices for detailed visualization. Format: comma-separated list')
    parser.add_argument('--save-spectra-samples', type=str, default=None,
                       help='Sample indices to save complete spectra data. Format: comma-separated list')
    parser.add_argument('--save-sample-nc', type=bool, default=False,
                       help='Path to save sample results as .nc file')

    # Model optimization
    parser.add_argument('--compile', action='store_true', default=True,
                       help='Enable model compilation for inference optimization')
    
    # Data processing parameters
    parser.add_argument('--rescale-forcings', action='store_true',
                       help='Use raw normalized forcing values')
    parser.add_argument('--norm-stats-path', type=str, default="./data/data_validate_norm_stats.json",
                       help='Path to normalization statistics JSON file')
    
    return parser.parse_args()

def parse_sample_indices(indices_str: str, max_samples: int) -> List[int]:
    """Parse sample indices from string format"""
    if indices_str is None:
        return None
    
    if ':' in indices_str:
        # Format: "start:end:step"
        parts = indices_str.split(':')
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if parts[1] else max_samples
        step = int(parts[2]) if len(parts) > 2 and parts[2] else 1
        return list(range(start, min(end, max_samples), step))
    else:
        # Format: comma-separated list
        return [int(x.strip()) for x in indices_str.split(',')]

if __name__ == '__main__':
    args = parse_args()
    
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    # Parse sample indices
    ds_info = load_dataset_info(args.data_path)
    max_samples = ds_info['num_sequences'] - args.lead_time
    
    if args.sample_indices:
        sample_indices = parse_sample_indices(args.sample_indices, max_samples)
    else:
        sample_indices = list(range(0, 4201, 6))
    if args.viz_samples:
        viz_samples = parse_sample_indices(args.viz_samples, max_samples)
    else:
        viz_samples = list(range(0, 700, 60))
    if args.save_spectra_samples:
        spectra_samples = parse_sample_indices(args.save_spectra_samples, max_samples)
    else:
        spectra_samples = None
    
    logger.info(f"Inference configuration: {vars(args)}")
    logger.info(f"Processing {len(sample_indices)} samples")
    if viz_samples:
        logger.info(f"Creating detailed visualizations for {len(viz_samples)} samples")
    if spectra_samples:
        logger.info(f"Saving complete spectra data for {len(spectra_samples)} samples")
    
    run_inference(
        data_path=args.data_path,
        model_path=args.model_path,
        config_file=args.config_file,
        results_dir=args.results_dir,
        batch_size=args.batch_size,
        lead_time=args.lead_time,
        sample_indices=sample_indices,
        create_viz_for_samples=viz_samples,
        save_spectra_samples=spectra_samples,
        device_str=args.device,
        compile_model=args.compile,
        save_sample_results=args.save_sample_nc,
        rescale_forcings=args.rescale_forcings,
        norm_stats_path=args.norm_stats_path
    )
