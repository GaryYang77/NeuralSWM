"""
海浪谱可视化模块：绘制单个站点的预测谱与真实谱对比

Created on 2025-10-18
@author: Yang
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc
from typing import Optional, List, Tuple
import logging


def plot_spectrum_comparison(
    nc_file_path: str,
    lon_idx: int,
    lat_idx: int,
    L_subfig: int = 3,
    save_path: Optional[str] = None,
    logger: Optional[logging.Logger] = None
):
    """
    绘制指定站点的海浪谱预测值与真实值对比
    
    Args:
        nc_file_path: NetCDF 文件路径
        lon_idx: 经度索引
        lat_idx: 纬度索引
        L_subfig: 要显示的时间步子图数量
        save_path: 保存路径（如果为None则显示图像）
        logger: 日志记录器
    """
    if logger:
        logger.info(f"Loading spectrum data from {nc_file_path}")
    else:
        print(f"Loading spectrum data from {nc_file_path}")
    
    # 打开 NetCDF 文件
    try:
        dataset = nc.Dataset(nc_file_path, 'r')
    except Exception as e:
        error_msg = f"无法打开文件: {e}"
        if logger:
            logger.error(error_msg)
        else:
            print(error_msg)
        return
    
    # 读取数据
    try:
        spectrum_pred = dataset.variables['spectrum_pred'][:]  # [L, W, H, D, F]
        spectrum_true = dataset.variables['spectrum_true'][:]  # [L, W, H, D, F]
        
        # 尝试读取真实的经纬度数据
        try:
            lon_data = dataset.variables['lon'][:]  # [W]
            lat_data = dataset.variables['lat'][:]  # [H]
        except KeyError:
            # 如果没有经纬度变量，设置为None
            lon_data = None
            lat_data = None
            if logger:
                logger.warning("未找到经纬度数据，将使用索引值")
            else:
                print("警告：未找到经纬度数据，将使用索引值")
    except KeyError as e:
        error_msg = f"缺少必要的变量: {e}"
        if logger:
            logger.error(error_msg)
        else:
            print(error_msg)
        dataset.close()
        return
    
    L, W, H, D, F = spectrum_pred.shape
    
    # 验证索引范围
    if lon_idx < 0 or lon_idx >= W:
        error_msg = f"经度索引 {lon_idx} 超出范围 [0, {W-1}]"
        if logger:
            logger.error(error_msg)
        else:
            print(error_msg)
        dataset.close()
        return
    
    if lat_idx < 0 or lat_idx >= H:
        error_msg = f"纬度索引 {lat_idx} 超出范围 [0, {H-1}]"
        if logger:
            logger.error(error_msg)
        else:
            print(error_msg)
        dataset.close()
        return
    
    # 提取指定站点的数据
    point_pred = spectrum_pred[:, lon_idx, lat_idx, :, :]  # [L, D, F]
    point_true = spectrum_true[:, lon_idx, lat_idx, :, :]  # [L, D, F]
    
    # 判断是否为有效海洋点（检查是否全为0或NaN）
    is_valid_ocean = False
    for t in range(L):
        pred_t = point_pred[t]
        true_t = point_true[t]
        
        # 检查是否有非零且非NaN的数据
        pred_valid = np.sum(~np.isnan(pred_t) & (pred_t != 0))
        true_valid = np.sum(~np.isnan(true_t) & (true_t != 0))
        
        if pred_valid > 0 or true_valid > 0:
            is_valid_ocean = True
            break
    
    if not is_valid_ocean:
        error_msg = f"站点 (lon_idx={lon_idx}, lat_idx={lat_idx}) 不是有效的海洋点（数据全为0或NaN）"
        if logger:
            logger.error(error_msg)
        else:
            print(error_msg)
        dataset.close()
        return
    
    if logger:
        logger.info(f"站点 (lon_idx={lon_idx}, lat_idx={lat_idx}) 是有效海洋点，开始绘制...")
    else:
        print(f"站点 (lon_idx={lon_idx}, lat_idx={lat_idx}) 是有效海洋点，开始绘制...")
    
    # 确定要展示的时间步索引
    if L_subfig >= L:
        selected_indices = list(range(L))
        n_plots = L
    else:
        if L_subfig == 1:
            selected_indices = [L // 2]
        else:
            selected_indices = np.linspace(0, L-1, L_subfig, dtype=int).tolist()
        n_plots = L_subfig
    
    # 准备方向和频率数据
    # 方向：0-360度，每15度一个（24个方向），最后一个重复第一个以闭合极坐标图
    directions = np.arange(7.5, 352.5 + 15, 15)  # 24个方向
    directions_plot = np.append(directions, directions[0])  # 添加第一个方向以闭合
    
    # 频率：按照给定的公式
    frequencies = np.full(F, 0.03453) * (1.1 ** np.arange(0, F))
    
    # 创建图形 - 2行n_plots列
    fig, axes = plt.subplots(2, n_plots, figsize=(5*n_plots, 12),
                            subplot_kw={'projection': 'polar'})
    
    if n_plots == 1:
        axes = axes.reshape(2, 1)
    
    # 设置全局字体
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 10
    
    # 计算全局颜色范围（使用所有选中时间步的数据）
    all_pred_data = point_pred[selected_indices]
    all_true_data = point_true[selected_indices]
    
    # 替换NaN为0
    all_pred_data = np.nan_to_num(all_pred_data)
    all_true_data = np.nan_to_num(all_true_data)
    
    # 统一的全局颜色范围
    vmin_global = 0
    vmax_global = max(np.max(all_pred_data), np.max(all_true_data))
    
    if vmax_global == 0:
        vmax_global = 1  # 避免除以0
    
    # 用于存储第一个contour对象，用于创建共享colorbar
    contour_for_cbar = None
    
    # 绘制每个时间步
    for i, t_idx in enumerate(selected_indices):
        # 提取当前时间步的数据
        pred_data = point_pred[t_idx]  # [D, F]
        true_data = point_true[t_idx]  # [D, F]
        
        # 准备绘图数据（添加一行以闭合极坐标图）
        pred_plot = np.zeros([D + 1, F])
        true_plot = np.zeros([D + 1, F])
        
        pred_plot[:D] = np.nan_to_num(pred_data)
        pred_plot[-1] = pred_plot[0]  # 闭合
        
        true_plot[:D] = np.nan_to_num(true_data)
        true_plot[-1] = true_plot[0]  # 闭合
        
        # 创建用于绘图的网格
        R, Theta = np.meshgrid(frequencies, np.radians(directions_plot))
        
        # 绘制预测谱（第一行） - 使用全局统一的颜色范围
        ax_pred = axes[0, i]
        contour_pred = ax_pred.contourf(Theta, R, pred_plot, levels=50, 
                                       cmap='hot_r', vmin=vmin_global, vmax=vmax_global)
        
        # 保存第一个contour对象用于创建colorbar
        if contour_for_cbar is None:
            contour_for_cbar = contour_pred
        
        # 绘制真实谱（第二行） - 使用全局统一的颜色范围
        ax_true = axes[1, i]
        contour_true = ax_true.contourf(Theta, R, true_plot, levels=50, 
                                       cmap='hot_r', vmin=vmin_global, vmax=vmax_global)
        
        # 添加统计信息
        pred_max = np.max(pred_plot)
        true_max = np.max(true_plot)
        pred_sum = np.sum(pred_plot)
        true_sum = np.sum(true_plot)
        
        stats_text_pred = f'Max: {pred_max:.3f}\nSum: {pred_sum:.2f}'
        stats_text_true = f'Max: {true_max:.3f}\nSum: {true_sum:.2f}'
        
        # 在极坐标图上添加文本比较困难，所以我们在标题中添加统计信息
        ax_pred.set_title(f'Predicted Spectrum - Time Step {t_idx + 1}\n{stats_text_pred}', 
                         fontsize=11, pad=25)
        ax_true.set_title(f'True Spectrum - Time Step {t_idx + 1}\n{stats_text_true}', 
                         fontsize=11, pad=25)
        
        # 设置极坐标图的方向
        ax_pred.set_theta_zero_location('N')  # 北向为0度
        ax_pred.set_theta_direction(-1)  # 顺时针方向
        ax_true.set_theta_zero_location('N')  # 北向为0度
        ax_true.set_theta_direction(-1)  # 顺时针方向
    
    # 获取真实的经纬度值用于标题
    if lon_data is not None and lat_data is not None:
        lon_value = lon_data[lon_idx]
        lat_value = lat_data[lat_idx]
        title_text = f'Wave Spectrum Comparison at Point (Lon={lon_value:.2f}°, Lat={lat_value:.2f}°)'
    else:
        title_text = f'Wave Spectrum Comparison at Point (lon_idx={lon_idx}, lat_idx={lat_idx})'
    
    # 设置总标题
    fig.suptitle(title_text, fontsize=16, y=0.98)
    
    # 先调整布局，为colorbar留出空间
    plt.tight_layout(rect=[0, 0.08, 1, 0.96], h_pad=3.0, w_pad=2.0)
    
    # 创建横向的共享 colorbar，放在图像底部
    # 使用所有子图作为参考
    cbar_ax = fig.add_axes([0.15, 0.02, 0.7, 0.02])  # [left, bottom, width, height]
    cbar = fig.colorbar(contour_for_cbar, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Energy Density (m²/Hz/°)', 
                   fontsize=12, fontweight='normal', family='Times New Roman')
    cbar.ax.tick_params(labelsize=10)
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        if logger:
            logger.info(f"Spectrum comparison saved to {save_path}")
        else:
            print(f"Spectrum comparison saved to {save_path}")
    else:
        plt.show()
    
    # 关闭数据集
    dataset.close()


def batch_plot_spectrum_points(
    nc_file_path: str,
    points: List[Tuple[int, int]],
    L_subfig: int = 3,
    save_dir: str = './spectrum_results',
    logger: Optional[logging.Logger] = None
):
    """
    批量绘制多个站点的海浪谱对比
    
    Args:
        nc_file_path: NetCDF 文件路径
        points: 站点列表，每个元素为 (lon_idx, lat_idx)
        L_subfig: 要显示的时间步子图数量
        save_dir: 保存目录
        logger: 日志记录器
    """
    os.makedirs(save_dir, exist_ok=True)
    
    if logger:
        logger.info(f"开始批量绘制 {len(points)} 个站点的海浪谱对比")
    else:
        print(f"开始批量绘制 {len(points)} 个站点的海浪谱对比")
    
    for idx, (lon_idx, lat_idx) in enumerate(points):
        save_path = os.path.join(save_dir, f'spectrum_lon{lon_idx}_lat{lat_idx}.png')
        
        if logger:
            logger.info(f"[{idx+1}/{len(points)}] 绘制站点 (lon={lon_idx}, lat={lat_idx})")
        else:
            print(f"[{idx+1}/{len(points)}] 绘制站点 (lon={lon_idx}, lat={lat_idx})")
        
        plot_spectrum_comparison(
            nc_file_path=nc_file_path,
            lon_idx=lon_idx,
            lat_idx=lat_idx,
            L_subfig=L_subfig,
            save_path=save_path,
            logger=logger
        )
    
    if logger:
        logger.info(f"批量绘制完成！结果保存在 {save_dir}")
    else:
        print(f"批量绘制完成！结果保存在 {save_dir}")


# 示例使用
if __name__ == '__main__':
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # NetCDF 文件路径
    nc_file = './legacy/test_results/sample_spectra/sample_000000.nc'
    # nc_file = './infer_results/model_default_with_theta/sample_spectra/sample_000000.nc'
    
    # 示例1: 绘制单个站点
    logger.info("=" * 80)
    logger.info("示例1: 绘制单个站点")
    logger.info("=" * 80)
    
    plot_spectrum_comparison(
        nc_file_path=nc_file,
        lon_idx=18,  # 中间位置
        lat_idx=22,  # 中间位置
        L_subfig=3,
        save_path='./spectrum_single_point.png',
        logger=logger
    )
    
    # 示例2: 批量绘制多个站点
    # logger.info("\n" + "=" * 80)
    # logger.info("示例2: 批量绘制多个站点")
    # logger.info("=" * 80)
    
    # # 选择几个不同位置的点
    # test_points = [
    #     (10, 10),  # 左下
    #     (18, 22),  # 中间
    #     (30, 35),  # 右上
    #     (5, 40),   # 左上
    #     (32, 10),  # 右下
    # ]
    
    # batch_plot_spectrum_points(
    #     nc_file_path=nc_file,
    #     points=test_points,
    #     L_subfig=3,
    #     save_dir='./spectrum_batch_results',
    #     logger=logger
    # )
    
    # logger.info("\n所有绘图完成！")