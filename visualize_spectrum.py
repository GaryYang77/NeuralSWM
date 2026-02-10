"""
海浪谱可视化模块：柔和过渡的 White-Inferno 风格 (无等高线版)
Created on 2025-11-20
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import netCDF4 as nc
from typing import Optional

# 设置全局字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 10

def get_smooth_white_inferno():
    """
    创建平滑过渡的 White -> Inferno_r Colormap
    不再是生硬的白色切入，而是添加一段 "White -> Pale Yellow" 的渐变缓冲区。
    """
    # 1. 获取标准的 inferno_r (从浅黄到黑)
    # 取 200 个颜色点
    inferno_colors = plt.cm.inferno_r(np.linspace(0, 1, 200))
    
    # 2. 获取 inferno_r 的起始颜色 (浅黄色)
    first_yellow = inferno_colors[0] # RGBA
    
    # 3. 创建一段 "纯白 -> 浅黄" 的过渡色
    # 我们生成 30 个过渡点，让白色平滑地变成 inferno 的起点
    n_fade = 20
    white = np.array([1.0, 1.0, 1.0, 1.0]) # RGBA White
    
    # 使用线性插值生成过渡带
    fade_colors = np.zeros((n_fade, 4))
    for i in range(4): # R, G, B, A
        fade_colors[:, i] = np.linspace(white[i], first_yellow[i], n_fade)
        
    # 4. 拼接: [平滑过渡带] + [Inferno主体]
    final_colors = np.vstack((fade_colors, inferno_colors))
    
    # 5. 生成 Colormap
    new_cmap = mcolors.LinearSegmentedColormap.from_list("smooth_white_inferno", final_colors)
    return new_cmap

def plot_spectrum_paper_style(
    nc_file_path: str,
    lon_idx: int,
    lat_idx: int,
    step_indices=[0, 11, 23, 35, 47],
    save_path: Optional[str] = None,
):
    print(f"Drawing station: lon_idx={lon_idx}, lat_idx={lat_idx} (Smooth & No Lines)")
    
    # 1. 读取数据
    try:
        dataset = nc.Dataset(nc_file_path, 'r')
        spectrum_pred = dataset.variables['spectrum_pred'][:] 
        spectrum_true = dataset.variables['spectrum_true'][:]
        
        try:
            lon_val = dataset.variables['lon'][lon_idx]
            lat_val = dataset.variables['lat'][lat_idx]
            loc_str = f"Lon: {lon_val:.1f}°, Lat: {lat_val:.1f}°"
        except:
            loc_str = f"Loc: ({lon_idx}, {lat_idx})"
        dataset.close()
    except Exception as e:
        print(f"Error: {e}")
        return
        
    L, W, H, D, F = spectrum_pred.shape
    point_pred = spectrum_pred[:, lon_idx, lat_idx, :, :]
    point_true = spectrum_true[:, lon_idx, lat_idx, :, :]

    # 2. 准备坐标系
    directions = np.arange(7.5, 352.5 + 15, 15)
    directions_plot = np.append(directions, directions[0])
    theta = np.radians(directions_plot)
    
    freq_values = np.full(F, 0.03453) * (1.1 ** np.arange(0, F))
    R, Theta = np.meshgrid(freq_values, theta)
    
    # 3. 选择时间步
    time_indices = step_indices
    L_subfig = len(step_indices)
    # if L_subfig > len(time_indices): L_subfig = len(time_indices)

    # 4. 获取平滑的 Colormap
    wave_cmap = get_smooth_white_inferno()
    
    # 计算统一范围
    all_data = np.concatenate([point_pred[time_indices], point_true[time_indices]])
    vmax = np.percentile(all_data, 99.8)
    vmin = 0.0
    
    # 增加 levels 的数量，使渐变看起来非常平滑（因为我们去掉了轮廓线）
    levels = np.linspace(vmin, vmax, 100)

    levels_lines = np.linspace(vmax * 0.05, vmax * 0.9, 7) # 画7根线
    
    # 创建画布
    fig, axes = plt.subplots(2, L_subfig, figsize=(3.5 * L_subfig, 7),
                            subplot_kw={'projection': 'polar'})
    
    if L_subfig == 1: axes = axes.reshape(2, 1)
    
    # 美化函数
    def style_polar_ax(ax, title_text=""):
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        
        ax.set_rlim(0, 0.4) 
        ticks = [0.1, 0.2, 0.3, 0.4]
        ax.set_rticks(ticks)
        ax.set_rlabel_position(63) 
        ax.set_yticklabels([f'{x}Hz' for x in ticks], fontsize=7, color='black')
        
        # 网格线保持淡灰色
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5, color='gray')
        ax.set_title(title_text, fontsize=11, pad=10, fontweight='bold')
        ax.tick_params(axis='x', pad=2, labelsize=8)

    contour_obj = None
    rows_labels = ['ERA5', 'NeuralWave']
    
    for col, t_idx in enumerate(time_indices):
        data_pair = [point_true[t_idx], point_pred[t_idx]]
        
        for row in range(2):
            ax = axes[row, col]
            
            Z = data_pair[row]
            Z_plot = np.zeros((D + 1, F))
            Z_plot[:D, :] = np.nan_to_num(Z)
            Z_plot[-1, :] = Z_plot[0, :] 
            
            # === 核心修改 ===
            # 1. 使用 smooth_white_inferno
            # 2. 去掉了 contour (画线) 函数
            # 3. levels=100 保证填充足够细腻
            cf = ax.contourf(Theta, R, Z_plot, levels=levels, 
                            cmap=wave_cmap, extend='max', vmin=vmin, vmax=vmax)
            
            # ax.contour(Theta, R, Z_plot, levels=levels_lines, 
            #           colors='#333333', linewidths=0.3, alpha=0.6)
            
            if contour_obj is None: contour_obj = cf
            
            if row == 0:
                title = f"Time Step {t_idx}" 
            else:
                title = ""
                
            if col == 0:
                ax.text(-0.3, 0.5, rows_labels[row], transform=ax.transAxes, 
                       rotation=90, va='center', ha='right', fontsize=12, fontweight='bold')

            style_polar_ax(ax, title)

    # Colorbar
    fig.subplots_adjust(right=0.9)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(contour_obj, cax=cbar_ax)
    cbar.set_label('Spectral Density ($m^2 s$)', fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    # 消除 colorbar 分割线
    cbar.solids.set_edgecolor("face")
    
    fig.suptitle(f"Directional Wave Spectra Comparison\n{loc_str}", fontsize=14, y=0.98)
    plt.tight_layout(rect=[0.02, 0, 0.9, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Saved smooth figure to {save_path}")
    else:
        plt.show()

if __name__ == '__main__':
    nc_file = './infer_results/run_96/sample_spectra/sample_000000.nc'
    step_indices = list(range(0,239,36))
    plot_spectrum_paper_style(
        nc_file_path=nc_file,
        lon_idx=18, 
        lat_idx=22,
        step_indices=step_indices,
        save_path='./fig_white_inferno.png'
    )