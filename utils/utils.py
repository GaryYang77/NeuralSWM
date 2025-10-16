import numpy as np
import dask.array as da
import torch
from typing import Dict
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def get_integral_m_numpy(spectrum_distribution, df, dtheta, frequencies, order: int=0, dim: tuple=(-2,-1)):
        """计算谱矩 - numpy版本（基于原始torch版本）"""
        return np.sum(spectrum_distribution * df * dtheta * (frequencies ** order), axis=dim)
    
def get_integral_m_dask(spectrum_distribution, df, dtheta, frequencies, order: int=0, dim: tuple=(-2,-1)):
    """计算谱矩 - dask版本（基于原始torch版本）"""
    return da.sum(spectrum_distribution * df * dtheta * (frequencies ** order), axis=dim)

def calculate_wave_parameters(spectra: np.ndarray, freq: np.ndarray, theta: np.ndarray, use_dask: bool = True) -> Dict[str, np.ndarray]:
    """
    从波谱计算积分参数
    严格按照原始的get_integral_m方法进行计算
    
    Args:
        spectra: 波谱数据 [..., D, F]
        freq: 频率数组
        theta: 方向数组（度）
        use_dask: 是否使用dask处理大数组
        
    Returns:
        包含SWH, MWD, MWP的字典
    """
    # 准备频率和方向增量
    dtheta = np.abs(theta[1] - theta[0]) * np.pi / 180.0  # 转换为弧度
    df = np.diff(freq, prepend=freq[0:1])  # 频率增量
    
    # 准备频率和方向数组，匹配spectra的维度
    freq_array = freq[None, ...]  # 为了广播
    theta_rad = theta * np.pi / 180.0  # 转换为弧度
    
    # 使用dask处理大数组
    if use_dask and spectra.size > 1e6:
        spectra_da = da.from_array(spectra, chunks='auto')
        df_da = da.from_array(df, chunks='auto')
        dtheta_da = da.from_array(np.array(dtheta), chunks='auto')
        freq_da = da.from_array(freq_array, chunks='auto')
        theta_rad_da = da.from_array(theta_rad, chunks='auto')
        
        # 计算积分参数 - 使用get_integral_m方法
        # m0 (零阶矩) - 用于计算SWH
        m0 = get_integral_m_dask(spectra_da, df_da, dtheta_da, freq_da, order=0)
        swh = 4 * da.sqrt(m0 + 1e-16)
        
        # 计算平均波向 (MWD) - 使用方向谱矩
        # 先计算方向加权的谱矩
        cos_theta_weighted = da.cos(theta_rad_da)[..., None] * spectra_da * df_da * dtheta_da
        sin_theta_weighted = da.sin(theta_rad_da)[..., None] * spectra_da * df_da * dtheta_da
        
        CF = da.sum(cos_theta_weighted, axis=(-2, -1))
        SF = da.sum(sin_theta_weighted, axis=(-2, -1))
        
        # 计算主波向（从北向，顺时针）
        mwd = da.rad2deg(da.arctan2(SF + 1e-16, CF + 1e-16) + np.pi) % 360
        
        # 计算平均周期 (MWP) - 使用频率谱矩
        # m_-1 (负一阶矩)
        m_neg1 = get_integral_m_dask(spectra_da, df_da, dtheta_da, freq_da, order=-1)
        mwp = m_neg1 / (m0 + 1e-16)
        
        # 计算结果
        return {
            'swh': swh.compute(),
            'mwd': mwd.compute(),
            'mwp': mwp.compute()
        }
    else:
        # 直接numpy计算 - 使用get_integral_m方法
        # m0 (零阶矩) - 用于计算SWH
        m0 = get_integral_m_numpy(spectra, df, dtheta, freq_array, order=0)
        swh = 4 * np.sqrt(m0 + 1e-16)
        
        # 计算平均波向 (MWD) - 使用方向谱矩
        # 先计算方向加权的谱矩
        cos_theta_weighted = np.cos(theta_rad)[..., None] * spectra * df * dtheta
        sin_theta_weighted = np.sin(theta_rad)[..., None] * spectra * df * dtheta
        
        CF = np.sum(cos_theta_weighted, axis=(-2, -1))
        SF = np.sum(sin_theta_weighted, axis=(-2, -1))
        
        # 计算主波向（从北向，顺时针）
        mwd = np.rad2deg(np.arctan2(SF + 1e-16, CF + 1e-16) + np.pi) % 360
        
        # 计算平均周期 (MWP) - 使用频率谱矩
        # m_-1 (负一阶矩)
        m_neg1 = get_integral_m_numpy(spectra, df, dtheta, freq_array, order=-1)
        mwp = m_neg1 / (m0 + 1e-16)
        
        return {
            'swh': swh,
            'mwd': mwd,
            'mwp': mwp
        }
    
def _calculate_overall_metrics_from_params(self, pred_params: Dict, label_params: Dict, masks: np.ndarray) -> Dict:
    """
    从已加载的积分参数计算整体指标
    """
    metrics = {}
    
    for param in ['swh', 'mwd', 'mwp']:
        pred = pred_params[param]
        label = label_params[param]
        
        # 应用掩码
        if masks.ndim == 3:  # [sample, lon, lat]
            mask_expanded = masks[:, None, :, :]  # [sample, 1, lon, lat]
            mask_expanded = np.broadcast_to(mask_expanded, pred.shape)
        else:
            mask_expanded = masks
        
        # 展平并应用mask
        pred_flat = pred[mask_expanded]
        label_flat = label[mask_expanded]
        
        if len(pred_flat) > 0:
            metrics[f'{param}_mse'] = mean_squared_error(label_flat, pred_flat)
            metrics[f'{param}_rmse'] = np.sqrt(metrics[f'{param}_mse'])
            metrics[f'{param}_mae'] = mean_absolute_error(label_flat, pred_flat)
            
            try:
                metrics[f'{param}_r2'] = r2_score(label_flat, pred_flat)
            except:
                metrics[f'{param}_r2'] = np.nan
        else:
            for metric_name in ['mse', 'rmse', 'mae', 'r2']:
                metrics[f'{param}_{metric_name}'] = np.nan
    
    return metrics

def calculate_batch_metrics(pred_params: Dict, label_params: Dict, mask: torch.Tensor) -> Dict:
    """计算批次指标"""
    metrics = {}
    
    for param in ['swh', 'mwd', 'mwp']:
        pred = pred_params[param]
        label = label_params[param]
        
        mask_np = mask.squeeze(-1).unsqueeze(1).repeat([1,pred.shape[1],1,1]).cpu().numpy()
        
        # 展平并应用mask
        pred_flat = pred[mask_np]
        label_flat = label[mask_np]
        
        if len(pred_flat) > 0:
            metrics[f'{param}_mse'] = mean_squared_error(label_flat, pred_flat)
            metrics[f'{param}_rmse'] = np.sqrt(metrics[f'{param}_mse'])
            metrics[f'{param}_mae'] = mean_absolute_error(label_flat, pred_flat)
            
            try:
                metrics[f'{param}_r2'] = r2_score(label_flat, pred_flat)
            except:
                metrics[f'{param}_r2'] = np.nan
        else:
            for metric_name in ['mse', 'rmse', 'mae', 'r2']:
                metrics[f'{param}_{metric_name}'] = np.nan
    
    return metrics