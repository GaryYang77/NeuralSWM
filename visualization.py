# -*- coding: utf-8 -*-
"""
Created on Wed Jul 24 15:24:47 2025

@author: Yang

Visualization module based on integrated parameters: efficiently visualize using pre-computed SWH, MWD, MWP
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
from typing import Optional, List, Tuple, Union, Dict
from scipy.interpolate import griddata
from scipy import ndimage
import logging
import json

def load_normalization_stats(stats_file_path: str = "./data/data_validate_norm_stats.json") -> Dict:
    """
    Load data normalization statistics

    Args:
        stats_file_path: Path to the statistics file

    Returns:
        norm_stats: Dictionary containing normalization statistics
    """
    try:
        with open(stats_file_path, 'r') as f:
            norm_stats = json.load(f)
        return norm_stats
    except FileNotFoundError:
        logging.warning(f"Normalization stats file not found: {stats_file_path}")
        return None
    except Exception as e:
        logging.warning(f"Error loading normalization stats: {e}")
        return None

def reverse_rescale_forcing_data(forcing_data: np.ndarray, forcing_type: str,
                                norm_stats: Dict) -> np.ndarray:
    """
    Reverse process preprocessed forcing data back to original scale

    Formula derivation:
    Original data: rescaled = ((original - norm_mean) / norm_std) * spectrum_std + spectrum_mean
    Reverse: original = ((rescaled - spectrum_mean) / spectrum_std) * norm_std + norm_mean

    Args:
        forcing_data: Preprocessed forcing data
        forcing_type: Forcing type ('bathymetry', 'u_wind', 'v_wind')
        norm_stats: Normalization statistics

    Returns:
        original_data: Original scale data after reverse processing
    """
    if norm_stats is None:
        logging.warning("No normalization stats available, returning original data")
        return forcing_data
    
    try:
        spectrum_mean = norm_stats['spectrum']['norm_mean']
        spectrum_std = norm_stats['spectrum']['norm_std']
        
        forcing_mean = norm_stats[forcing_type]['norm_mean']
        forcing_std = norm_stats[forcing_type]['norm_std']
        
        # Reverse processing formula
        original_data = ((forcing_data - spectrum_mean) / spectrum_std) * forcing_std + forcing_mean
        
        return original_data
        
    except KeyError as e:
        logging.warning(f"Missing normalization stats for {forcing_type}: {e}")
        return forcing_data
    except Exception as e:
        logging.warning(f"Error in reverse rescaling {forcing_type}: {e}")
        return forcing_data

def get_directional_colormap():
    """Get directional colormap (for MWD)"""
    colors = ['red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple', 'magenta', 'red']
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('directional', colors, N=n_bins)
    return cmap

def calculate_circular_metrics(pred_valid: np.ndarray, label_valid: np.ndarray,
                               metric_type: str = 'RMSE'):
    """
    Calculate error metrics for circular variables (e.g., MWD) using vectorized angle difference method

    Args:
        pred_valid: Predicted values (degrees)
        label_valid: Ground truth values (degrees)
        metric_type: Metric type ['RMSE', 'MAE', 'Bias']

    Returns:
        metric_value: Calculated metric value
    """
    # Convert to radians
    pred_rad = np.deg2rad(pred_valid)
    label_rad = np.deg2rad(label_valid)
    
    # Convert angles to unit vectors
    pred_x, pred_y = np.cos(pred_rad), np.sin(pred_rad)
    label_x, label_y = np.cos(label_rad), np.sin(label_rad)
    
    # Compute vector dot product (cosine value)
    cos_d = np.clip(pred_x * label_x + pred_y * label_y, -1.0, 1.0)
    
    # Get angle difference via arccos (degrees)
    delta_deg = np.rad2deg(np.arccos(cos_d))
    
    if metric_type == 'RMSE':
        return np.sqrt(np.mean(delta_deg**2))
    elif metric_type == 'MAE':
        return np.mean(delta_deg)
    elif metric_type == 'Bias':
        # For circular variables, bias needs special handling
        # Calculate deviation of mean vector direction
        mean_pred_x, mean_pred_y = np.mean(pred_x), np.mean(pred_y)
        mean_label_x, mean_label_y = np.mean(label_x), np.mean(label_y)
        mean_cos_d = np.clip(mean_pred_x * mean_label_x + mean_pred_y * mean_label_y, -1.0, 1.0)
        return np.rad2deg(np.arccos(mean_cos_d))
    else:
        raise ValueError(f"Unknown metric_type: {metric_type}")

def calculate_spatial_metrics_from_params(pred_params: np.ndarray, label_params: np.ndarray,
                                        masks: np.ndarray, metric_type='RMSE', target_var='swh'):
    """
    Calculate spatially distributed evaluation metrics based on integrated parameters

    Args:
        pred_params: [B, L, W, H] Predicted integrated parameters
        label_params: [B, L, W, H] Ground truth integrated parameters
        masks: [B, L, W, H] Masks
        metric_type: Metric type
        target_var: Target variable ['swh', 'mwd', 'mwp']

    Returns:
        spatial_metrics: [W, H] Spatial metric distribution
    """
    B, L, W, H = pred_params.shape
    spatial_metrics = np.full((W, H), np.nan)
    
    # Check if it's a circular variable
    is_circular = (target_var == 'mwd')
    
    for i in range(W):
        for j in range(H):
            # Extract all time series data for this spatial point
            pred_point = pred_params[:, :, i, j].flatten()  # [B*L]
            label_point = label_params[:, :, i, j].flatten()  # [B*L]
            mask_point = masks[:, :, i, j].flatten()  # [B*L]
            
            # Apply mask
            pred_valid = pred_point[mask_point]
            label_valid = label_point[mask_point]
            
            # Remove NaN values
            valid_idx = ~(np.isnan(pred_valid) | np.isnan(label_valid))
            if np.sum(valid_idx) > 1:  # Need at least 2 valid points
                pred_clean = pred_valid[valid_idx]
                label_clean = label_valid[valid_idx]
                
                if is_circular and metric_type in ['RMSE', 'MAE']:
                    # Use vectorized angle difference method for circular variables
                    spatial_metrics[i, j] = calculate_circular_metrics(
                        pred_clean, label_clean, metric_type
                    )
                else:
                    # Non-circular variables use standard method
                    if metric_type == 'RMSE':
                        spatial_metrics[i, j] = np.sqrt(mean_squared_error(label_clean, pred_clean))
                    elif metric_type == 'MAE':
                        spatial_metrics[i, j] = mean_absolute_error(label_clean, pred_clean)
                    elif metric_type == 'R2':
                        try:
                            spatial_metrics[i, j] = r2_score(label_clean, pred_clean)
                        except:
                            spatial_metrics[i, j] = np.nan
                    elif metric_type == 'Relative_Error':
                        spatial_metrics[i, j] = np.mean(np.abs((pred_clean - label_clean) / (label_clean + 1e-8)))
    
    return spatial_metrics

def plot_integral_params_comparison_from_params(pred_params: np.ndarray, label_params: np.ndarray, 
                                              masks: np.ndarray, target_var='swh', sample_idx=0, 
                                              L_subfig=6, save_path=None, selected_points=None, 
                                              lon=None, lat=None, times=None):
    """
    Visualize comparison based on pre-computed integrated parameters

    Args:
        pred_params: [B, L, W, H] Predicted integrated parameters
        label_params: [B, L, W, H] Ground truth integrated parameters
        masks: [B, L, W, H] Masks
        target_var: Target variable ['swh', 'mwd', 'mwp']
        sample_idx: Sample index
        L_subfig: Number of subplots
        save_path: Save path
        selected_points: List of selected spatial points [(i1,j1), (i2,j2), ...]
        lon: Longitude array [W]
        lat: Latitude array [H]
        times: Time array
    """
    # Extract data for specified sample
    pred_sample = pred_params[sample_idx]  # [L, W, H]
    label_sample = label_params[sample_idx]  # [L, W, H]
    mask_sample = masks[sample_idx]  # [L, W, H]
    
    L, W, H = pred_sample.shape
    
    # Determine time step indices to display
    if L_subfig >= L:
        selected_indices = list(range(L))
        n_plots = L
    else:
        if L_subfig == 1:
            selected_indices = [L // 2]
        else:
            selected_indices = np.linspace(0, L-1, L_subfig, dtype=int).tolist()
        n_plots = L_subfig
    
    # Apply mask
    pred_masked = np.where(mask_sample, pred_sample, np.nan)
    label_masked = np.where(mask_sample, label_sample, np.nan)
    
    # Set parameter-specific attributes
    if target_var == 'swh':
        param_name = 'SWH (m)'
        cmap = 'viridis_r'
    elif target_var == 'mwd':
        param_name = 'MWD (°)'
        cmap = get_directional_colormap()
    elif target_var == 'mwp':
        param_name = 'MWP (s)'
        cmap = 'plasma'
    
    # Calculate data range
    valid_pred = pred_masked[~np.isnan(pred_masked)]
    valid_label = label_masked[~np.isnan(label_masked)]
    
    if len(valid_pred) > 0 and len(valid_label) > 0:
        if target_var == 'mwd':
            vmin, vmax = 0, 360  # Direction angle fixed range
        else:
            all_valid = np.concatenate([valid_pred, valid_label])
            vmin, vmax = np.percentile(all_valid, [2, 98])
    else:
        vmin, vmax = 0, 1
    
    # Create figure
    fig, axes = plt.subplots(2, n_plots, figsize=(4*n_plots, 8))
    if n_plots == 1:
        axes = axes.reshape(2, 1)
    
    # Plot each time step
    for i, t_idx in enumerate(selected_indices):
        pred_t = pred_masked[t_idx]  # [W, H]
        label_t = label_masked[t_idx]  # [W, H]
        
        # Prediction result
        im1 = axes[0, i].imshow(np.rot90(pred_t), origin='lower', cmap=cmap, 
                               vmin=vmin, vmax=vmax, aspect='equal')
        
        # Calculate time label
        if times is not None and len(times) > t_idx:
            time_str = pd.to_datetime(times[t_idx]).strftime('%m-%d %H:%M') if hasattr(pd.to_datetime(times[t_idx]), 'strftime') else f"t+{t_idx+1}"
        else:
            time_str = f"t+{t_idx+1}h"
        
        axes[0, i].set_title(f'Predicted {param_name}\n{time_str}')
        
        # Set axis
        if lon is not None and lat is not None:
            lon_ticks = np.linspace(0, W-1, min(6, W))
            lat_ticks = np.linspace(0, H-1, min(6, H))
            lon_labels = [f"{lon[int(tick)]:.1f}" for tick in lon_ticks]
            lat_labels = [f"{lat[H-1-int(tick)]:.1f}" for tick in lat_ticks]
            
            axes[0, i].set_xticks(lon_ticks)
            axes[0, i].set_xticklabels(lon_labels)
            axes[0, i].set_yticks(lat_ticks)
            axes[0, i].set_yticklabels(lat_labels)
            axes[0, i].set_xlabel('Longitude')
            axes[0, i].set_ylabel('Latitude')
        else:
            axes[0, i].set_xlabel('Longitude Index')
            axes[0, i].set_ylabel('Latitude Index')
        
        # Ground truth result
        im2 = axes[1, i].imshow(np.rot90(label_t), origin='lower', cmap=cmap, 
                               vmin=vmin, vmax=vmax, aspect='equal')
        axes[1, i].set_title(f'True {param_name}\n{time_str}')
        
        # Set axis
        if lon is not None and lat is not None:
            axes[1, i].set_xticks(lon_ticks)
            axes[1, i].set_xticklabels(lon_labels)
            axes[1, i].set_yticks(lat_ticks)
            axes[1, i].set_yticklabels(lat_labels)
            axes[1, i].set_xlabel('Longitude')
            axes[1, i].set_ylabel('Latitude')
        else:
            axes[1, i].set_xlabel('Longitude Index')
            axes[1, i].set_ylabel('Latitude Index')
        
        # Mark selected points on ground truth plot
        if selected_points is not None:
            for pt_idx, (pt_i, pt_j) in enumerate(selected_points[:9]):
                plot_j = pt_i
                plot_i = H - 1 - pt_j
                
                letter = chr(ord('a') + pt_idx)
                # axes[1, i].plot(plot_j, plot_i, 'ro', markersize=8, markeredgecolor='white', 
                #                markeredgewidth=1.5)
                axes[1, i].text(plot_j, plot_i, letter, ha='center', va='center', 
                               fontsize=10, fontweight='bold', color='white')
        
        # Add colorbar
        if target_var == 'mwd':
            ticks = np.arange(0, 361, 60)
        else:
            ticks = np.linspace(vmin, vmax, 6)
        
        cbar1 = fig.colorbar(im1, ax=axes[0, i], shrink=0.5, aspect=20)
        cbar1.set_label(param_name)
        cbar1.set_ticks(ticks)
        cbar1.set_ticklabels([f"{tick:.1f}" for tick in ticks])
        
        cbar2 = fig.colorbar(im2, ax=axes[1, i], shrink=0.5, aspect=20)
        cbar2.set_label(param_name)
        cbar2.set_ticks(ticks)
        cbar2.set_ticklabels([f"{tick:.1f}" for tick in ticks])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_spatial_metrics_from_params(pred_params: np.ndarray, label_params: np.ndarray,
                                    masks: np.ndarray, target_var='swh', save_path=None,
                                    lon=None, lat=None):
    """
    Plot spatial distribution of metrics based on integrated parameters

    Args:
        pred_params: [B, L, W, H] Predicted integrated parameters
        label_params: [B, L, W, H] Ground truth integrated parameters
        masks: [B, L, W, H] Masks
        target_var: Target variable ['swh', 'mwd', 'mwp']
        save_path: Save path
        lon: Longitude array [W]
        lat: Latitude array [H]
    """
    B, L, W, H = pred_params.shape
    
    # Calculate spatial metric distribution
    metrics_to_plot = ['RMSE', 'MAE', 'R2', 'Relative_Error']
    spatial_metrics = {}
    
    for metric in metrics_to_plot:
        spatial_metrics[metric] = calculate_spatial_metrics_from_params(
            pred_params, label_params, masks, metric, target_var
        )
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    # Prepare lon/lat axis settings
    if lon is not None and lat is not None:
        lon_ticks = np.linspace(0, W-1, min(6, W))
        lat_ticks = np.linspace(0, H-1, min(6, H))
        lon_labels = [f"{lon[int(tick)]:.1f}" for tick in lon_ticks]
        lat_labels = [f"{lat[H-1-int(tick)]:.1f}" for tick in lat_ticks]
    
    for i, metric in enumerate(metrics_to_plot):
        metric_data = spatial_metrics[metric]
        
        # Set colormap and range
        if metric == 'R2':
            vmin, vmax = 0, 1
            cmap = 'RdBu_r'
        else:
            valid_data = metric_data[~np.isnan(metric_data)]
            if len(valid_data) > 0:
                vmin, vmax = np.percentile(valid_data, [2, 98])
                cmap = 'viridis_r'
            else:
                vmin, vmax = 0, 1
                cmap = 'viridis_r'
        
        # Plot main metric distribution
        im = axes[i].imshow(np.rot90(metric_data), origin='lower', cmap=cmap, 
                           vmin=vmin, vmax=vmax, aspect='equal')
        
        title = f'{metric} - {target_var.upper()}'
        axes[i].set_title(title, fontsize=11)
        
        # Set lon/lat axis
        if lon is not None and lat is not None:
            axes[i].set_xticks(lon_ticks)
            axes[i].set_xticklabels(lon_labels)
            axes[i].set_yticks(lat_ticks)
            axes[i].set_yticklabels(lat_labels)
            axes[i].set_xlabel('Longitude')
            axes[i].set_ylabel('Latitude')
        else:
            axes[i].set_xlabel('Longitude Index')
            axes[i].set_ylabel('Latitude Index')
        
        # Add colorbar
        cbar = fig.colorbar(im, ax=axes[i], shrink=0.8, aspect=20)
        cbar.set_label(metric)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_time_series_from_params(pred_params: np.ndarray, label_params: np.ndarray, 
                                masks: np.ndarray, target_var='swh', sample_idx=0, 
                                selected_points=None, save_path=None, times=None):
    """
    基于积分参数绘制指定空间点的时间序列
    
    Args:
        pred_params: [B, L, W, H] 预测积分参数
        label_params: [B, L, W, H] 真实积分参数
        masks: [B, L, W, H] 掩码
        target_var: 目标变量 ['swh', 'mwd', 'mwp']
        sample_idx: 样本索引
        selected_points: 选择的空间点列表 [(i1,j1), (i2,j2), ...]
        save_path: 保存路径
        times: 时间数组
        
    Returns:
        selected_points: 返回实际选择的点坐标
    """
    # Extract data for specified sample
    pred_sample = pred_params[sample_idx]  # [L, W, H]
    label_sample = label_params[sample_idx]  # [L, W, H]
    mask_sample = masks[sample_idx]  # [L, W, H]
    
    L, W, H = pred_sample.shape
    
    # Apply mask
    pred_masked = np.where(mask_sample, pred_sample, np.nan)
    label_masked = np.where(mask_sample, label_sample, np.nan)
    
    # If no points specified, automatically select 9 valid points
    if selected_points is None:
        valid_mask = np.all(mask_sample, axis=0)  # [W, H]
        valid_indices = np.where(valid_mask)
        
        if len(valid_indices[0]) >= 9:
            n_points = len(valid_indices[0])
            selected_idx = np.random.choice(n_points, 9, replace=False)
            selected_points = [(valid_indices[0][i], valid_indices[1][i]) for i in selected_idx]
        else:
            selected_points = [(valid_indices[0][i], valid_indices[1][i]) 
                             for i in range(len(valid_indices[0]))]
            while len(selected_points) < 9:
                i, j = np.random.randint(0, W), np.random.randint(0, H)
                if (i, j) not in selected_points:
                    selected_points.append((i, j))
    
    # Create figure
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    
    # Prepare time axis labels
    if times is not None and len(times) >= L:
        time_labels = [pd.to_datetime(t).strftime('%m-%d %H:%M') if hasattr(pd.to_datetime(t), 'strftime') else f"t+{i+1}" for i, t in enumerate(times[:L])]
        time_steps = np.arange(1, L + 1)
        use_time_labels = True
    else:
        time_steps = np.arange(1, L + 1)
        time_labels = [f"{t}h" for t in time_steps]
        use_time_labels = False
    
    param_name = {'swh': 'SWH (m)', 'mwd': 'MWD (°)', 'mwp': 'MWP (s)'}[target_var]
    
    for idx, (i, j) in enumerate(selected_points[:9]):
        # Extract time series for this point
        pred_series = pred_masked[:, i, j]
        label_series = label_masked[:, i, j]
        
        # Plot time series
        axes[idx].plot(time_steps, label_series, 'o-', label='True', linewidth=2, markersize=6)
        axes[idx].plot(time_steps, pred_series, 's-', label='Predicted', linewidth=2, markersize=6)
        
        # Set title with letter labels
        letter = chr(ord('a') + idx)
        axes[idx].set_title(f'Point {letter.upper()} ({i}, {j})')
        
        # Set x-axis
        if use_time_labels:
            axes[idx].set_xlabel('Time')
            axes[idx].set_xticks(time_steps)
            axes[idx].set_xticklabels(time_labels, rotation=45, ha='right')
        else:
            axes[idx].set_xlabel('Lead Time (hours)')
            axes[idx].set_xticks(time_steps)
        
        axes[idx].set_ylabel(param_name)
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.suptitle(f'Time Series Comparison - {target_var.upper()}', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return selected_points

def create_comprehensive_visualization_from_params(pred_params_dict: Dict[str, np.ndarray], 
                                                 label_params_dict: Dict[str, np.ndarray],
                                                 masks: np.ndarray, target_var='swh', 
                                                 sample_idx=0, save_dir='./visualization_results',
                                                 lon=None, lat=None, times=None, forcings=None):
    """
    基于已计算的积分参数创建综合可视化报告
    
    Args:
        pred_params_dict: 预测积分参数字典 {'swh': [...], 'mwd': [...], 'mwp': [...]}
        label_params_dict: 真实积分参数字典
        masks: [B, L, W, H] 掩码
        target_var: 目标变量 ['swh', 'mwd', 'mwp']
        sample_idx: 样本索引
        save_dir: 保存目录
        lon: 经度数组 [W]
        lat: 纬度数组 [H]
        times: 时间数组
        forcings: [B, L, W, H, C] 强迫场数据
    """
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"\n--- Creating Comprehensive Visualization for {target_var.upper()} (from integral params) ---")
    
    pred_params = pred_params_dict[target_var]
    label_params = label_params_dict[target_var]
    
    # 1. Time series comparison - plot first to get selected points
    print("1. Creating time series comparison and getting selected points...")
    selected_points = plot_time_series_from_params(
        pred_params, label_params, masks,
        target_var=target_var, sample_idx=sample_idx,
        times=times,
        save_path=os.path.join(save_dir, f'{target_var}_time_series_sample_{sample_idx}.png')
    )
    
    # 2. Integrated parameter comparison - annotate with selected points
    print("2. Creating integral parameter comparison with point annotations...")
    plot_integral_params_comparison_from_params(
        pred_params, label_params, masks,
        target_var=target_var, sample_idx=sample_idx,
        selected_points=selected_points,
        lon=lon, lat=lat, times=times,
        save_path=os.path.join(save_dir, f'{target_var}_comparison_sample_{sample_idx}.png')
    )
    
    # 3. Spatial metric distribution
    print("3. Creating spatial metrics distribution...")
    plot_spatial_metrics_from_params(
        pred_params, label_params, masks,
        target_var=target_var,
        lon=lon, lat=lat,
        save_path=os.path.join(save_dir, f'{target_var}_spatial_metrics.png')
    )
    
    # 4. Forcing distribution (if forcing data is provided)
    if forcings is not None:
        print("4. Creating forcing fields distribution...")
        plot_forcing_fields(
            forcings=forcings,
            sample_idx=sample_idx,
            times=times,
            lon=lon, lat=lat,
            save_path=os.path.join(save_dir, f'{target_var}_forcing_fields.png')
        )
    
    print(f"--- Visualization completed! Results saved to {save_dir} ---")
    print(f"Selected points for analysis: {selected_points[:9]}")
    
    return selected_points


#%% viualization part from inference
def create_overall_visualizations(
        pred_params: Dict, 
        label_params: Dict, 
        masks: np.ndarray,
        results_dir: str,
        lead_time: int,
        logger: logging.Logger
    ):
    """
    基于已计算的积分参数创建整体可视化
    
    Args:
    pred_params: 预测积分参数字典 {'swh': [...], 'mwd': [...], 'mwp': [...]}
    label_params: 真实积分参数字典
    masks: 掩码数组
    results_dir: 结果保存目录
    lead_time: 预报时长
    logger: 日志记录器
    """
    logger.info("Creating overall visualizations from integral parameters...")
    
    viz_dir = os.path.join(results_dir, "visualizations", "overall")
    os.makedirs(viz_dir, exist_ok=True)
    
    # 创建组合散点图（一行三列）
    plot_combined_scatter_comparison(
        pred_params, label_params, masks,
        save_path=os.path.join(viz_dir, 'combined_scatter_comparison.png'),
        logger=logger
    )
    
    # 为每个参数创建其他可视化
    for param in ['swh', 'mwd', 'mwp']:
        logger.info(f"Creating overall visualization for {param.upper()}...")
        
        # 创建评价指标随时间步变化的图表
        plot_metrics_vs_timestep(
            pred_params[param], label_params[param], masks,
            param=param, lead_time=lead_time,
            save_path=os.path.join(viz_dir, f'{param}_metrics_vs_timestep.png'),
            logger=logger
        )
        
        # 创建整体统计分布
        plot_overall_statistics(
            pred_params[param], label_params[param], masks,
            param=param, save_path=os.path.join(viz_dir, f'{param}_statistics.png'),
            logger=logger
        )
    
    logger.info(f"Overall visualizations saved to {viz_dir}")

def plot_combined_scatter_comparison(pred_params: Dict, label_params: Dict, 
                                           masks: np.ndarray, save_path: str, logger: logging.Logger):
    """
    改进版散点图：整合高斯平滑密度 + 向量化角度评估 + 美观绘图风格
    """

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    param_configs = {
        'swh': {'name': 'SWH (m)', 'color': 'blue', 'unit': 'm'},
        'mwd': {'name': 'MWD (°)', 'color': 'green', 'unit': '°'},
        'mwp': {'name': 'MWP (s)', 'color': 'red', 'unit': 's'}
    }

    for i, param in enumerate(['swh', 'mwd', 'mwp']):
        ax = axes[i]
        pred_data = pred_params[param]
        label_data = label_params[param]

        # 掩码展开
        mask_flat = np.tile(masks.squeeze(-1)[:, None, ...],
                            (1, pred_data.shape[1], 1, 1)).flatten()
        pred_flat = pred_data.flatten()[mask_flat]
        label_flat = label_data.flatten()[mask_flat]

        valid_mask = ~(np.isnan(pred_flat) | np.isnan(label_flat))
        pred_valid = pred_flat[valid_mask]
        label_valid = label_flat[valid_mask]

        if len(pred_valid) == 0:
            ax.text(0.5, 0.5, f'No valid data for {param.upper()}',
                    transform=ax.transAxes, ha='center', va='center')
            continue

        if param == 'mwd':
            # --- 向量化角度差法 ---
            pred_rad = np.deg2rad(pred_valid)
            label_rad = np.deg2rad(label_valid)
            pred_x, pred_y = np.cos(pred_rad), np.sin(pred_rad)
            label_x, label_y = np.cos(label_rad), np.sin(label_rad)
            cos_d = np.clip(pred_x * label_x + pred_y * label_y, -1.0, 1.0)
            delta_deg = np.rad2deg(np.arccos(cos_d))

            mae = np.mean(delta_deg)
            rmse = np.sqrt(np.mean(delta_deg**2))
            ss_res = np.sum((1 - cos_d)**2)
            ss_tot = np.sum((1 - np.mean(cos_d))**2)
            # r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            r2 = r2_score(label_valid, pred_valid)

        else:
            mse = mean_squared_error(label_valid, pred_valid)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(label_valid, pred_valid)
            r2 = r2_score(label_valid, pred_valid)

        bins = 120
        sigma = 10.0
        cmap = 'magma_r'
        s = 10
        alpha = 1.0

        min_val = np.nanmin([pred_valid.min(), label_valid.min()])
        max_val = np.nanmax([pred_valid.max(), label_valid.max()])
        axis_min = min_val
        axis_max = max_val

        H, xe, ye = np.histogram2d(label_valid, pred_valid,
                                   bins=bins,
                                   range=[[axis_min, axis_max], [axis_min, axis_max]])
        sH = ndimage.gaussian_filter(H, sigma=sigma, order=0, mode='constant', cval=0.0)
        H, sH = H.T, sH.T
        Hind = np.ravel(H)

        xc = (xe[:-1] + xe[1:]) / 2.0
        yc = (ye[:-1] + ye[1:]) / 2.0
        xv, yv = np.meshgrid(xc, yc)

        x_scatter = np.ravel(xv)[Hind != 0]
        y_scatter = np.ravel(yv)[Hind != 0]
        z_density = np.ravel(sH)[Hind != 0]

        non_zero_mask = z_density != 0
        x_scatter_nz = x_scatter[non_zero_mask]
        y_scatter_nz = y_scatter[non_zero_mask]
        z_density_nz = z_density[non_zero_mask]
        z_norm = ((z_density_nz - z_density_nz.min()) /
                  (np.ptp(z_density_nz) + 1e-8)) if len(z_density_nz) > 0 else np.array([])

        if len(z_density_nz) > 0:
            scatter_plot = ax.scatter(x_scatter_nz, y_scatter_nz, edgecolor='none',
                                      c=z_norm, cmap=cmap, alpha=alpha, s=s)
            cbar = fig.colorbar(scatter_plot, ax=ax)
            cbar.set_label('Density', fontproperties=FontProperties(family='Times New Roman', size=14))
            cbar.ax.tick_params(labelsize=14)
            
            cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])
            cbar.set_ticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1'])

            for label in cbar.ax.get_yticklabels():
                label.set_fontproperties(FontProperties(family='Times New Roman', size=10))

        ax.plot([axis_min, axis_max], [axis_min, axis_max], 'b--', lw=1.5)
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
        ax.grid(True, linestyle='--', alpha=0.7)

        font_axes = FontProperties(family='Times New Roman', size=14)
        ax.set_xlabel(f'True {param_configs[param]["name"]}', fontproperties=font_axes)
        ax.set_ylabel(f'Predicted {param_configs[param]["name"]}', fontproperties=font_axes)

        textstr = (f"RMSE = {rmse:.3f} {param_configs[param]['unit']}\n"
                   f"MAE  = {mae:.3f} {param_configs[param]['unit']}\n"
                   f"R²   = {r2:.3f}")
        font_stats = FontProperties(family='Times New Roman', size=15, weight='bold')
        ax.text(0.03, 0.97, textstr, transform=ax.transAxes,
                fontproperties=font_stats, color='red',
                verticalalignment='top', horizontalalignment='left')

        ax.set_title(f"{param.upper()} Comparison", fontproperties=FontProperties(family='Times New Roman', size=16))

        logger.info(f"{param.upper()} → RMSE={rmse:.3f}, MAE={mae:.3f}, R²={r2:.3f}")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Fancy scatter comparison saved to {save_path}")


def plot_overall_scatter_comparison(pred_data: np.ndarray, label_data: np.ndarray, 
                    masks: np.ndarray, param: str, save_path: str, 
                    logger: logging.Logger):
    """
    创建整体散点图比较
    
    Args:
    pred_data: 预测数据
    label_data: 真实数据
    masks: 掩码数组
    param: 参数名称
    save_path: 保存路径
    logger: 日志记录器
    """
    # Apply mask并展平
    mask_flat = np.tile(masks.squeeze(-1)[:,None,...], (1,pred_data.shape[1],1,1)).flatten()
    pred_flat = pred_data.flatten()[mask_flat]
    label_flat = label_data.flatten()[mask_flat]
    
    # 移除 NaN 值
    valid_mask = ~(np.isnan(pred_flat) | np.isnan(label_flat))
    pred_valid = pred_flat[valid_mask]
    label_valid = label_flat[valid_mask]
    
    if len(pred_valid) == 0:
        logger.warning(f"No valid data for {param} scatter plot")
        return
    
    # 计算指标 - 对MWD使用向量化角度差法
    if param == 'mwd':
        # 使用向量化角度差法
        rmse = calculate_circular_metrics(pred_valid, label_valid, 'RMSE')
        mae = calculate_circular_metrics(pred_valid, label_valid, 'MAE')
        r2 = r2_score(label_valid, pred_valid)
    else:
        # 非环状变量使用标准方法
        mse = mean_squared_error(label_valid, pred_valid)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(label_valid, pred_valid)
        r2 = r2_score(label_valid, pred_valid)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    
    # 散点图
    ax.scatter(label_valid, pred_valid, alpha=0.5, s=1)
    
    # 1:1 线
    min_val = min(np.min(label_valid), np.min(pred_valid))
    max_val = max(np.max(label_valid), np.max(pred_valid))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='1:1 Line')
    
    # 设置标签和标题
    param_name = {'swh': 'SWH (m)', 'mwd': 'MWD (°)', 'mwp': 'MWP (s)'}[param]
    ax.set_xlabel(f'True {param_name}')
    ax.set_ylabel(f'Predicted {param_name}')
    ax.set_title(f'Overall {param.upper()} Comparison\n'
        f'RMSE: {rmse:.3f}, MAE: {mae:.3f}, R²: {r2:.3f}')
    
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"{param.upper()} scatter plot saved: RMSE={rmse:.3f}, R²={r2:.3f}")

def plot_metrics_vs_timestep(pred_data: np.ndarray, label_data: np.ndarray,
                masks: np.ndarray, param: str, lead_time: int, 
                save_path: str, logger: logging.Logger):
    """
    创建评价指标随时间步变化的图表
    
    Args:
    pred_data: 预测数据 [N_samples, lead_time, W, H]
    label_data: 真实数据
    masks: 掩码数组
    param: 参数名称
    lead_time: 预报时长
    save_path: 保存路径
    logger: 日志记录器
    """
    # 为每个时间步计算指标
    time_steps = np.arange(1, lead_time + 1)
    
    metrics_by_timestep = {
        'rmse': [],
        'mae': [],
        'r2': [],
        'bias': []
    }
    
    for t in range(lead_time):
        # 获取当前时间步的数据
        pred_t = pred_data[:, t, :, :]  # [N_samples, W, H]
        label_t = label_data[:, t, :, :]  # [N_samples, W, H]
        
        mask_t = masks.squeeze(-1)  # [N_samples, W, H]
        
        # 展平并应用掩码
        pred_flat = pred_t[mask_t]
        label_flat = label_t[mask_t]
        
        # 移除 NaN 值
        valid_mask = ~(np.isnan(pred_flat) | np.isnan(label_flat))
        pred_valid = pred_flat[valid_mask]
        label_valid = label_flat[valid_mask]
        
        if len(pred_valid) > 0:
            # 计算指标 - 对MWD使用向量化角度差法
            if param == 'mwd':
                # 使用向量化角度差法
                rmse = calculate_circular_metrics(pred_valid, label_valid, 'RMSE')
                mae = calculate_circular_metrics(pred_valid, label_valid, 'MAE')
                try:
                    r2 = r2_score(label_valid, pred_valid)
                except:
                    r2 = np.nan
                # 对于环状变量的bias也使用特殊计算
                bias = calculate_circular_metrics(pred_valid, label_valid, 'Bias')
            else:
                # 非环状变量使用标准方法
                mse = mean_squared_error(label_valid, pred_valid)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(label_valid, pred_valid)
                try:
                    r2 = r2_score(label_valid, pred_valid)
                except:
                    r2 = np.nan
                bias = np.mean(pred_valid - label_valid)
            
            metrics_by_timestep['rmse'].append(rmse)
            metrics_by_timestep['mae'].append(mae)
            metrics_by_timestep['r2'].append(r2)
            metrics_by_timestep['bias'].append(bias)
        else:
            # 如果没有有效数据，填充NaN
            for metric in metrics_by_timestep.keys():
                metrics_by_timestep[metric].append(np.nan)
    
    # Create figure - 2x2 子图
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    axes = axes.flatten()
    
    param_name = {'swh': 'SWH (m)', 'mwd': 'MWD (°)', 'mwp': 'MWP (s)'}[param]
    
    # 绘制每个指标
    metric_configs = {
        'rmse': {'title': f'{param.upper()} RMSE vs Time Step', 'ylabel': f'RMSE ({param_name})', 'color': 'red'},
        'mae': {'title': f'{param.upper()} MAE vs Time Step', 'ylabel': f'MAE ({param_name})', 'color': 'blue'},
        'r2': {'title': f'{param.upper()} R² vs Time Step', 'ylabel': 'R²', 'color': 'green'},
        'bias': {'title': f'{param.upper()} Bias vs Time Step', 'ylabel': f'Bias ({param_name})', 'color': 'purple'}
    }
    
    for i, (metric, config) in enumerate(metric_configs.items()):
        ax = axes[i]
        values = metrics_by_timestep[metric]
    
        # 绘制线图
        ax.plot(time_steps, values, 'o-', color=config['color'], linewidth=2, markersize=6)
        
        # 设置标签和标题
        ax.set_xlabel('Lead Time (hours)')
        ax.set_ylabel(config['ylabel'])
        ax.set_title(config['title'])
        ax.grid(True, alpha=0.3)
        
        # 对于bias，添加零线
        if metric == 'bias':
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # 对于R²，设置y轴范围
        if metric == 'r2':
            ax.set_ylim(-0.1, 1.1)
        
        # 添加数值标签
        for j, (x, y) in enumerate(zip(time_steps, values)):
            if not np.isnan(y):
                ax.annotate(f'{y:.3f}', (x, y), textcoords="offset points", 
                        xytext=(0,10), ha='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 记录日志
    logger.info(f"{param.upper()} metrics vs timestep saved")
    for metric, values in metrics_by_timestep.items():
        final_value = values[-1] if not np.isnan(values[-1]) else "N/A"
        logger.info(f"  Final {metric.upper()}: {final_value}")

def plot_spatial_mean_timeseries(pred_data: np.ndarray, label_data: np.ndarray,
                masks: np.ndarray, param: str, lead_time: int,
                save_path: str, logger: logging.Logger):
    """
    创建空间平均的时间序列
    
    Args:
    pred_data: 预测数据 [N_samples, lead_time, W, H]
    label_data: 真实数据
    masks: 掩码数组
    param: 参数名称
    lead_time: 预报时长
    save_path: 保存路径
    logger: 日志记录器
    """
    # 计算每个时间步的空间平均
    spatial_mask = masks.squeeze(-1)[:,None,...]
    spatial_mask = np.broadcast_to(spatial_mask, pred_data.shape)
    
    # Apply mask
    pred_masked = np.where(spatial_mask, pred_data, np.nan)
    label_masked = np.where(spatial_mask, label_data, np.nan)
    
    # 计算空间平均（忽略NaN）
    pred_spatial_mean = np.nanmean(pred_masked, axis=(0, 2, 3))  # [lead_time]
    label_spatial_mean = np.nanmean(label_masked, axis=(0, 2, 3))  # [lead_time]
    
    # 计算标准差
    pred_spatial_std = np.nanstd(pred_masked, axis=(0, 2, 3))
    label_spatial_std = np.nanstd(label_masked, axis=(0, 2, 3))
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    
    time_steps = np.arange(1, lead_time + 1)
    
    # 绘制平均值和标准差
    ax.errorbar(time_steps, label_spatial_mean, yerr=label_spatial_std, 
        label='True', capsize=5, linewidth=2, marker='o')
    ax.errorbar(time_steps, pred_spatial_mean, yerr=pred_spatial_std, 
        label='Predicted', capsize=5, linewidth=2, marker='s')
    
    param_name = {'swh': 'SWH (m)', 'mwd': 'MWD (°)', 'mwp': 'MWP (s)'}[param]
    ax.set_xlabel('Lead Time (hours)')
    ax.set_ylabel(f'Spatial Mean {param_name}')
    ax.set_title(f'Spatial Mean {param.upper()} vs Lead Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"{param.upper()} spatial mean timeseries saved")

def plot_overall_statistics(pred_data: np.ndarray, label_data: np.ndarray,
                masks: np.ndarray, param: str, save_path: str, 
                logger: logging.Logger):
    """
    创建整体统计分布图
    
    Args:
    pred_data: 预测数据
    label_data: 真实数据
    masks: 掩码数组
    param: 参数名称
    save_path: 保存路径
    logger: 日志记录器
    """
    from scipy import stats
    
    # Apply mask并展平
    mask_flat = np.tile(masks.squeeze(-1)[:,None,...], (1,pred_data.shape[1],1,1)).flatten()
    pred_flat = pred_data.flatten()[mask_flat]
    label_flat = label_data.flatten()[mask_flat]
    
    # 移除 NaN 值
    valid_mask = ~(np.isnan(pred_flat) | np.isnan(label_flat))
    pred_valid = pred_flat[valid_mask]
    label_valid = label_flat[valid_mask]
    
    if len(pred_valid) == 0:
        logger.warning(f"No valid data for {param} statistics plot")
        return
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 直方图比较
    axes[0, 0].hist(label_valid, bins=50, alpha=0.7, label='True', density=True)
    axes[0, 0].hist(pred_valid, bins=50, alpha=0.7, label='Predicted', density=True)
    param_name = {'swh': 'SWH (m)', 'mwd': 'MWD (°)', 'mwp': 'MWP (s)'}[param]
    axes[0, 0].set_xlabel(param_name)
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].set_title(f'{param.upper()} Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 误差直方图
    # 对MWD使用向量化角度差法计算误差
    if param == 'mwd':
        # 转换为弧度
        pred_rad = np.deg2rad(pred_valid)
        label_rad = np.deg2rad(label_valid)
        
        # Convert angles to unit vectors
        pred_x, pred_y = np.cos(pred_rad), np.sin(pred_rad)
        label_x, label_y = np.cos(label_rad), np.sin(label_rad)
        
        # Compute vector dot product (cosine value)
        cos_d = np.clip(pred_x * label_x + pred_y * label_y, -1.0, 1.0)
        
        # Get angle difference via arccos (degrees)
        error = np.rad2deg(np.arccos(cos_d))
    else:
        error = pred_valid - label_valid
        
    axes[0, 1].hist(error, bins=50, alpha=0.7, edgecolor='black')
    axes[0, 1].set_xlabel(f'Error ({param_name})')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title(f'{param.upper()} Error Distribution')
    axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Q-Q 图
    stats.probplot(error, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title(f'{param.upper()} Error Q-Q Plot')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 按值范围的误差分析
    # 将数据分为几个bin
    n_bins = 10
    bin_edges = np.percentile(label_valid, np.linspace(0, 100, n_bins + 1))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    bin_rmse = []
    bin_bias = []
    
    for i in range(n_bins):
        mask_bin = (label_valid >= bin_edges[i]) & (label_valid < bin_edges[i + 1])
        if np.sum(mask_bin) > 0:
            # 对MWD使用向量化角度差法
            if param == 'mwd':
                rmse_bin = calculate_circular_metrics(pred_valid[mask_bin], label_valid[mask_bin], 'RMSE')
                bias_bin = calculate_circular_metrics(pred_valid[mask_bin], label_valid[mask_bin], 'Bias')
            else:
                rmse_bin = np.sqrt(np.mean((pred_valid[mask_bin] - label_valid[mask_bin]) ** 2))
                bias_bin = np.mean(pred_valid[mask_bin] - label_valid[mask_bin])
            bin_rmse.append(rmse_bin)
            bin_bias.append(bias_bin)
        else:
            bin_rmse.append(np.nan)
            bin_bias.append(np.nan)
    
    ax2 = axes[1, 1]
    ax2.plot(bin_centers, bin_rmse, 'bo-', label='RMSE', linewidth=2)
    ax2.set_xlabel(f'True {param_name}')
    ax2.set_ylabel('RMSE')
    ax2.set_title(f'{param.upper()} RMSE vs Value Range')
    ax2.grid(True, alpha=0.3)
    
    # 添加bias到右轴
    ax2_twin = ax2.twinx()
    ax2_twin.plot(bin_centers, bin_bias, 'ro-', label='Bias', linewidth=2)
    ax2_twin.set_ylabel('Bias')
    ax2_twin.axhline(0, color='red', linestyle='--', alpha=0.5)
    
    # 合并图例
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"{param.upper()} statistics plot saved")

def plot_forcing_fields(forcings: np.ndarray, sample_idx: int = 0, L_subfig: int = 6,
                       save_path: str = None, lon: np.ndarray = None, lat: np.ndarray = None,
                       times: np.ndarray = None, logger: Optional[logging.Logger] = None,
                       norm_stats_file: str = None):
    """
    绘制强迫场分布（bathymetry和风矢量场）- 按时间步显示
    
    Args:
        forcings: [B, L, W, H, C] 强迫场数据，其中 C=3 (bathymetry, wind_u, wind_v)
        sample_idx: 样本索引
        L_subfig: 子图数量（时间步数）
        save_path: 保存路径
        lon: 经度数组 [W]
        lat: 纬度数组 [H]
        times: 时间数组
        logger: 日志记录器
        norm_stats_file: 归一化统计信息文件路径
    """
    if logger:
        logger.info("Creating forcing fields visualization...")
    
    B, L, W, H, C = forcings.shape
    
    # 加载归一化统计信息
    norm_stats = load_normalization_stats()
    
    # Extract data for specified sample
    forcing_sample = forcings[sample_idx]  # [L, W, H, C]
    
    # Determine time step indices to display
    if L_subfig >= L:
        selected_indices = list(range(L))
        n_plots = L
    else:
        if L_subfig == 1:
            selected_indices = [L // 2]
        else:
            selected_indices = np.linspace(0, L-1, L_subfig, dtype=int).tolist()
        n_plots = L_subfig
    
    # Create figure - 2行n_plots列 (第一行水深，第二行风矢量)
    fig, axes = plt.subplots(2, n_plots, figsize=(4*n_plots, 8))
    if n_plots == 1:
        axes = axes.reshape(2, 1)
    
    # Prepare lon/lat axis settings
    if lon is not None and lat is not None:
        lon_ticks = np.linspace(0, W-1, min(6, W))
        lat_ticks = np.linspace(0, H-1, min(6, H))
        lon_labels = [f"{lon[int(tick)]:.1f}" for tick in lon_ticks]
        lat_labels = [f"{lat[H-1-int(tick)]:.1f}" for tick in lat_ticks]
    
    # 计算各强迫场的全局颜色范围（使用反处理后的数据）
    # 1. Bathymetry
    bathy_data_all = forcing_sample[:, :, :, 0]  # [L, W, H]
    if norm_stats is not None:
        bathy_original = reverse_rescale_forcing_data(bathy_data_all, 'bathymetry', norm_stats)
    else:
        bathy_original = bathy_data_all
    
    # 将bathymetry < 0的部分设为NaN
    bathy_original = np.where(bathy_original < 0, np.nan, bathy_original)
    bathy_valid = bathy_original[~np.isnan(bathy_original)]
    
    if len(bathy_valid) > 0:
        bathy_vmin, bathy_vmax = np.percentile(bathy_valid, [2, 98])
    else:
        bathy_vmin, bathy_vmax = 0, 1
    
    # 2. Wind components
    wind_u_all = forcing_sample[:, :, :, 1]  # [L, W, H]
    wind_v_all = forcing_sample[:, :, :, 2]  # [L, W, H]
    
    if norm_stats is not None:
        wind_u_original = reverse_rescale_forcing_data(wind_u_all, 'u_wind', norm_stats)
        wind_v_original = reverse_rescale_forcing_data(wind_v_all, 'v_wind', norm_stats)
    else:
        wind_u_original = wind_u_all
        wind_v_original = wind_v_all
    
    # 计算风速
    wind_speed_all = np.sqrt(wind_u_original**2 + wind_v_original**2)  # [L, W, H]
    wind_speed_valid = wind_speed_all[~np.isnan(wind_speed_all)]
    
    if len(wind_speed_valid) > 0:
        wind_speed_vmin, wind_speed_vmax = 0, np.percentile(wind_speed_valid, 98)
    else:
        wind_speed_vmin, wind_speed_vmax = 0, 1
    
    # Plot each time step的强迫场
    for j, t_idx in enumerate(selected_indices):
        # Calculate time label
        if times is not None and len(times) > t_idx:
            time_str = pd.to_datetime(times[t_idx]).strftime('%m-%d %H:%M') if hasattr(pd.to_datetime(times[t_idx]), 'strftime') else f"t+{t_idx+1}"
        else:
            time_str = f"t+{t_idx+1}h"
        
        # 1. 第一行：绘制水深图 (bathymetry)
        bathy_data_t = bathy_original[t_idx, :, :]  # [W, H]
        
        im1 = axes[0, j].imshow(np.rot90(bathy_data_t), origin='lower', 
                               cmap='viridis', vmin=bathy_vmin, vmax=bathy_vmax, aspect='equal')
        
        axes[0, j].set_title(f'Bathymetry (m)\n{time_str}', fontsize=11)
        
        # Set lon/lat axis
        if lon is not None and lat is not None:
            axes[0, j].set_xticks(lon_ticks)
            axes[0, j].set_xticklabels(lon_labels)
            axes[0, j].set_yticks(lat_ticks)
            axes[0, j].set_yticklabels(lat_labels)
            axes[0, j].set_xlabel('Longitude')
            axes[0, j].set_ylabel('Latitude')
        else:
            axes[0, j].set_xlabel('Longitude Index')
            axes[0, j].set_ylabel('Latitude Index')
        
        # Add colorbar
        cbar1 = fig.colorbar(im1, ax=axes[0, j], shrink=0.6, aspect=15)
        cbar1.set_label('Bathymetry (m)', fontsize=9)
        
        # 添加统计信息
        valid_bathy = bathy_data_t[~np.isnan(bathy_data_t)]
        if len(valid_bathy) > 0:
            mean_val = np.mean(valid_bathy)
            std_val = np.std(valid_bathy)
            stats_text = f'μ:{mean_val:.1f}\nσ:{std_val:.1f}'
            axes[0, j].text(0.02, 0.98, stats_text, transform=axes[0, j].transAxes, 
                          verticalalignment='top', bbox=dict(boxstyle='round', 
                          facecolor='white', alpha=0.8), fontsize=8)
        
        # 2. 第二行：绘制风矢量图 (wind speed background + wind vectors)
        wind_u_t = wind_u_original[t_idx, :, :]  # [W, H]
        wind_v_t = wind_v_original[t_idx, :, :]  # [W, H]
        wind_speed_t = wind_speed_all[t_idx, :, :]  # [W, H]
        
        # 绘制风速背景
        im2 = axes[1, j].imshow(np.rot90(wind_speed_t), origin='lower', 
                               cmap='plasma', vmin=wind_speed_vmin, vmax=wind_speed_vmax, aspect='equal')
        
        # 创建网格点用于绘制矢量
        x_grid = np.arange(0, W, max(1, W//20))  # 减少箭头密度
        y_grid = np.arange(0, H, max(1, H//20))
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # 提取对应的风分量（注意坐标变换）
        # U_sample = wind_u_t[x_grid, :][:, y_grid]  # [len(x_grid), len(y_grid)]
        # V_sample = wind_v_t[x_grid, :][:, y_grid]
        
        # U_rotated = -V_sample.T 
        # V_rotated = U_sample.T
        
        # # 绘制风矢量箭头
        # axes[1, j].quiver(X, Y, U_rotated, V_rotated, 
        #                  scale_units='xy', scale=1, alpha=0.7, 
        #                  color='black', width=0.003)
        
        # axes[1, j].set_title(f'Wind Speed & Vectors (m/s)\n{time_str}', fontsize=11)
        
        # Set lon/lat axis
        if lon is not None and lat is not None:
            axes[1, j].set_xticks(lon_ticks)
            axes[1, j].set_xticklabels(lon_labels)
            axes[1, j].set_yticks(lat_ticks)
            axes[1, j].set_yticklabels(lat_labels)
            axes[1, j].set_xlabel('Longitude')
            axes[1, j].set_ylabel('Latitude')
        else:
            axes[1, j].set_xlabel('Longitude Index')
            axes[1, j].set_ylabel('Latitude Index')
        
        # Add colorbar
        cbar2 = fig.colorbar(im2, ax=axes[1, j], shrink=0.6, aspect=15)
        cbar2.set_label('Wind Speed (m/s)', fontsize=9)
        
        # 添加统计信息
        # valid_wind_speed = wind_speed_t[~np.isnan(wind_speed_t)]
        # if len(valid_wind_speed) > 0:
        #     mean_speed = np.mean(valid_wind_speed)
        #     std_speed = np.std(valid_wind_speed)
        #     stats_text = f'μ:{mean_speed:.1f}\nσ:{std_speed:.1f}'
        #     axes[1, j].text(0.02, 0.98, stats_text, transform=axes[1, j].transAxes, 
        #                   verticalalignment='top', bbox=dict(boxstyle='round', 
        #                   facecolor='white', alpha=0.8), fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        if logger:
            logger.info(f"Forcing fields visualization saved to {save_path}")
    else:
        plt.show()

#%% 以下是训练过程中的可视化
def plot_training_curves(train_losses: List[float], val_losses: List[float], 
                         save_path: str, logger: Optional[logging.Logger] = None):
    """
    绘制训练和验证损失曲线
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表  
        save_path: 保存路径
        logger: 日志记录器
    """
    if logger:
        logger.info("Creating training curves visualization...")
    
    epochs = range(1, len(train_losses) + 1)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 左图：线性尺度
    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=4)
    ax1.plot(epochs, val_losses, 'r-s', label='Validation Loss', linewidth=2, markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 添加最小值标注
    min_train_idx = np.argmin(train_losses)
    min_val_idx = np.argmin(val_losses)
    
    ax1.annotate(f'Min Train: {train_losses[min_train_idx]:.6f}', 
                xy=(min_train_idx + 1, train_losses[min_train_idx]),
                xytext=(10, 10), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='blue', alpha=0.3),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    ax1.annotate(f'Min Val: {val_losses[min_val_idx]:.6f}', 
                xy=(min_val_idx + 1, val_losses[min_val_idx]),
                xytext=(10, -15), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.3),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
    
    # 右图：对数尺度
    ax2.semilogy(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=4)
    ax2.semilogy(epochs, val_losses, 'r-s', label='Validation Loss', linewidth=2, markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss (log scale)')
    ax2.set_title('Training and Validation Loss (Log Scale)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    if logger:
        logger.info(f"Training curves saved to {save_path}")
        logger.info(f"Best training loss: {min(train_losses):.6f} at epoch {min_train_idx + 1}")
        logger.info(f"Best validation loss: {min(val_losses):.6f} at epoch {min_val_idx + 1}")

def plot_learning_rate_schedule(learning_rates: List[float], save_path: str, 
                               logger: Optional[logging.Logger] = None):
    """
    绘制学习率变化曲线
    
    Args:
        learning_rates: 学习率列表
        save_path: 保存路径
        logger: 日志记录器
    """
    if logger:
        logger.info("Creating learning rate schedule visualization...")
    
    epochs = range(1, len(learning_rates) + 1)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(epochs, learning_rates, 'g-o', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')  # 使用对数尺度显示学习率
    
    # 添加数值标注（每隔几个epoch标注一次）
    step = max(1, len(learning_rates) // 10)
    for i in range(0, len(learning_rates), step):
        ax.annotate(f'{learning_rates[i]:.2e}', 
                   xy=(i + 1, learning_rates[i]),
                   xytext=(0, 10), textcoords='offset points',
                   ha='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    if logger:
        logger.info(f"Learning rate schedule saved to {save_path}")

def create_training_summary_report(train_losses: List[float], val_losses: List[float],
                                  learning_rates: List[float], save_dir: str,
                                  logger: Optional[logging.Logger] = None,
                                  epoch_times: Optional[List[float]] = None,
                                  train_samples_per_sec: Optional[List[float]] = None,
                                  val_samples_per_sec: Optional[List[float]] = None):
    """
    创建训练总结报告
    
    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        learning_rates: 学习率列表
        save_dir: 保存目录
        logger: 日志记录器
    """
    if logger:
        logger.info("Creating training summary report...")
    
    os.makedirs(save_dir, exist_ok=True)
    
    # 绘制损失曲线
    plot_training_curves(
        train_losses, val_losses,
        save_path=os.path.join(save_dir, 'training_curves.png'),
        logger=logger
    )
    
    # 绘制学习率曲线
    if learning_rates:
        plot_learning_rate_schedule(
            learning_rates,
            save_path=os.path.join(save_dir, 'learning_rate_schedule.png'),
            logger=logger
        )
    
    # 创建文本总结
    summary_path = os.path.join(save_dir, 'training_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("Training Summary Report\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total Epochs: {len(train_losses)}\n")
        f.write(f"Final Training Loss: {train_losses[-1]:.6f}\n")
        f.write(f"Final Validation Loss: {val_losses[-1]:.6f}\n\n")
        
        min_train_idx = np.argmin(train_losses)
        min_val_idx = np.argmin(val_losses)
        
        f.write(f"Best Training Loss: {train_losses[min_train_idx]:.6f} at epoch {min_train_idx + 1}\n")
        f.write(f"Best Validation Loss: {val_losses[min_val_idx]:.6f} at epoch {min_val_idx + 1}\n\n")
        
        if learning_rates:
            f.write(f"Initial Learning Rate: {learning_rates[0]:.2e}\n")
            f.write(f"Final Learning Rate: {learning_rates[-1]:.2e}\n\n")
        
        if epoch_times:
            f.write(f"Average Epoch Time: {np.mean(epoch_times):.2f}s\n")
            f.write(f"Fastest Epoch Time: {np.min(epoch_times):.2f}s\n")
            f.write(f"Slowest Epoch Time: {np.max(epoch_times):.2f}s\n\n")

        if train_samples_per_sec:
            f.write(f"Average Train Samples/sec: {np.mean(train_samples_per_sec):.2f}\n")
            f.write(f"Best Train Samples/sec: {np.max(train_samples_per_sec):.2f}\n")
        if val_samples_per_sec:
            f.write(f"Average Val Samples/sec: {np.mean(val_samples_per_sec):.2f}\n")
            f.write(f"Best Val Samples/sec: {np.max(val_samples_per_sec):.2f}\n")
        if train_samples_per_sec or val_samples_per_sec:
            f.write("\n")

        # 计算一些统计信息
        train_improvement = (train_losses[0] - train_losses[-1]) / train_losses[0] * 100
        val_improvement = (val_losses[0] - val_losses[-1]) / val_losses[0] * 100
        
        f.write(f"Training Loss Improvement: {train_improvement:.2f}%\n")
        f.write(f"Validation Loss Improvement: {val_improvement:.2f}%\n\n")
        
        # 检查过拟合
        if len(train_losses) > 5:
            recent_train_trend = np.mean(train_losses[-5:]) - np.mean(train_losses[-10:-5]) if len(train_losses) >= 10 else 0
            recent_val_trend = np.mean(val_losses[-5:]) - np.mean(val_losses[-10:-5]) if len(val_losses) >= 10 else 0
            
            if recent_train_trend < 0 and recent_val_trend > 0:
                f.write("⚠️  Potential overfitting detected in recent epochs\n")
            elif recent_train_trend < 0 and recent_val_trend < 0:
                f.write("✅ Model is still improving on both training and validation\n")
    
    if logger:
        logger.info(f"Training summary report saved to {save_dir}")