#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成训练用的稀疏mask矩阵

该脚本用于生成控制训练数据密度的稀疏mask矩阵。
主要功能：
1. 基于原始陆地mask，在海洋点中随机选择一定比例的点用于训练
2. 支持设置海洋点的有效密度（0.1-1.0）
3. 固定随机种子，确保可复现性
4. 保存mask到nc文件，保留时间、经纬度等坐标信息

作者: Yang
创建日期: 2025-10-23
"""

import os
import numpy as np
import xarray as xr
import argparse
from typing import Tuple, Optional
from datetime import datetime


def create_sparse_ocean_mask(
    land_mask: np.ndarray,
    density: float = 1.0,
    random_seed: int = 42
) -> np.ndarray:
    """
    创建稀疏的海洋点mask矩阵
    
    参数:
        land_mask: 原始陆地mask，shape为 [T, W, H, 1] 或 [W, H, 1]
                  True/1表示陆地（不可用），False/0表示海洋（可用）
        density: 海洋点的有效密度，范围[0.1, 1.0]
                0.1表示只使用10%的海洋点，1.0表示使用所有海洋点
        random_seed: 随机种子，用于确保可复现性
    
    返回:
        sparse_mask: 稀疏mask矩阵，shape与land_mask相同
                    1表示该点可用于训练，0表示不可用
    """
    if not 0.1 <= density <= 1.0:
        raise ValueError(f"density必须在[0.1, 1.0]范围内，当前值: {density}")
    
    # 设置随机种子
    np.random.seed(random_seed)
    
    # 确保land_mask是布尔类型或0/1整数
    land_mask_bool = land_mask.astype(bool)
    
    # 初始化输出mask，先全部设为0（不可用）
    sparse_mask = np.zeros_like(land_mask, dtype=np.float32)
    
    # 获取shape
    original_shape = land_mask.shape
    
    # 如果是4维 [T, W, H, 1]，需要逐时间步处理
    if len(original_shape) == 4:
        T, W, H, C = original_shape
        print(f"处理4维mask: [T={T}, W={W}, H={H}, C={C}]")
        
        for t in range(T):
            # 提取当前时刻的陆地mask
            current_land_mask = land_mask_bool[t, :, :, 0]
            
            # 找到所有海洋点的索引（陆地mask为True的位置）
            ocean_indices = np.argwhere(current_land_mask)
            num_ocean_points = len(ocean_indices)
            
            if num_ocean_points == 0:
                print(f"警告: 时刻 {t} 没有海洋点")
                continue
            
            # 计算需要选择的海洋点数量
            num_selected = int(np.ceil(num_ocean_points * density))
            
            # 随机选择海洋点
            selected_indices = np.random.choice(
                num_ocean_points, 
                size=num_selected, 
                replace=False
            )
            
            # 将选中的海洋点设置为1（可用）
            for idx in selected_indices:
                w, h = ocean_indices[idx]
                sparse_mask[t, w, h, 0] = 1.0
            
            if t == 0 or (t + 1) % 100 == 0:
                ocean_ratio = num_ocean_points / (W * H) * 100
                selected_ratio = num_selected / num_ocean_points * 100
                print(f"  时刻 {t}: 海洋点={num_ocean_points} ({ocean_ratio:.1f}%), "
                      f"选中={num_selected} ({selected_ratio:.1f}%)")
    
    # 如果是3维 [W, H, 1]，直接处理
    elif len(original_shape) == 3:
        W, H, C = original_shape
        print(f"处理3维mask: [W={W}, H={H}, C={C}]")
        
        current_land_mask = land_mask_bool[:, :, 0]
        ocean_indices = np.argwhere(~current_land_mask)
        num_ocean_points = len(ocean_indices)
        
        if num_ocean_points == 0:
            raise ValueError("没有找到任何海洋点")
        
        num_selected = int(np.ceil(num_ocean_points * density))
        selected_indices = np.random.choice(
            num_ocean_points, 
            size=num_selected, 
            replace=False
        )
        
        for idx in selected_indices:
            w, h = ocean_indices[idx]
            sparse_mask[w, h, 0] = 1.0
        
        ocean_ratio = num_ocean_points / (W * H) * 100
        selected_ratio = num_selected / num_ocean_points * 100
        print(f"  海洋点={num_ocean_points} ({ocean_ratio:.1f}%), "
              f"选中={num_selected} ({selected_ratio:.1f}%)")
    
    else:
        raise ValueError(f"不支持的mask维度: {original_shape}")
    
    return sparse_mask


def generate_and_save_sparse_mask(
    data_path: str,
    output_dir: str = "./sparse_masks",
    density: float = 1.0,
    random_seed: int = 42,
    mask_name: Optional[str] = None
) -> str:
    """
    从数据集中读取陆地mask，生成稀疏mask并保存到本地nc文件
    
    参数:
        data_path: 包含原始mask的数据文件路径（.nc格式）
        output_dir: 保存生成的mask的目录
        density: 海洋点的有效密度
        random_seed: 随机种子
        mask_name: 自定义mask文件名，如果为None则自动生成
    
    返回:
        保存的mask文件路径
    """
    print(f"\n{'='*60}")
    print(f"生成稀疏训练mask")
    print(f"{'='*60}")
    print(f"数据路径: {data_path}")
    print(f"海洋点密度: {density * 100:.1f}%")
    print(f"随机种子: {random_seed}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取数据集中的mask和坐标信息
    print(f"\n正在读取数据集...")
    with xr.open_dataset(data_path) as ds:
        # 检查mask变量是否存在
        if 'mask' not in ds:
            raise ValueError(f"数据集中没有找到'mask'变量。可用变量: {list(ds.keys())}")
        
        # 读取mask数据
        land_mask = ds['mask'].values
        print(f"原始mask形状: {land_mask.shape}")
        print(f"数据维度: {ds.dims}")
        
        # 保存坐标信息
        coords = {}
        if 'batch' in ds.coords:
            coords['batch'] = ds.coords['batch']
        if 'lon' in ds.coords:
            coords['lon'] = ds.coords['lon']
        if 'lat' in ds.coords:
            coords['lat'] = ds.coords['lat']
        if 'channel_bathy' in ds.coords:
            coords['channel_bathy'] = ds.coords['channel_bathy']
        
        # 获取原始mask的维度名称
        mask_dims = ds['mask'].dims
        
        # 获取原始mask的属性
        mask_attrs = ds['mask'].attrs if hasattr(ds['mask'], 'attrs') else {}
    
    # 生成稀疏mask
    print(f"\n正在生成稀疏mask...")
    sparse_mask = create_sparse_ocean_mask(
        land_mask=land_mask,
        density=density,
        random_seed=random_seed
    )
    
    # 创建xarray DataArray，保留坐标信息
    print(f"\n正在创建xarray数据结构...")
    sparse_mask_da = xr.DataArray(
        sparse_mask,
        dims=mask_dims,
        coords=coords,
        name='sparse_mask',
        attrs={
            'description': f'Sparse training mask with {density*100:.1f}% ocean point density',
            'density': float(density),
            'random_seed': int(random_seed),
            'creation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'based_on_land_mask': 'True',
            'land_points_excluded': 'True',
            **mask_attrs  # 保留原始mask的属性
        }
    )
    
    # 创建Dataset
    sparse_mask_ds = xr.Dataset(
        {'sparse_mask': sparse_mask_da},
        attrs={
            'title': 'Sparse Training Mask for Wave Spectrum Model',
            'description': f'Generated sparse mask with {density*100:.1f}% ocean point density for data sparsity experiments',
            'source_data': os.path.basename(data_path),
            'density': float(density),
            'random_seed': int(random_seed),
            'creation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'creator': 'generate_sparse_mask.py'
        }
    )
    
    # 生成文件名
    if mask_name is None:
        mask_name = f"sparse_mask_density{int(density*100)}_seed{random_seed}.nc"
    elif not mask_name.endswith('.nc'):
        mask_name = f"{mask_name}.nc"
    
    output_path = os.path.join(output_dir, mask_name)
    
    # 保存为nc文件
    print(f"\n正在保存mask到: {output_path}")
    sparse_mask_ds.to_netcdf(output_path, mode='w')
    
    # 验证保存
    print(f"验证保存的文件...")
    with xr.open_dataset(output_path) as loaded_ds:
        loaded_mask = loaded_ds['sparse_mask'].values
        assert np.allclose(loaded_mask, sparse_mask), "保存的mask与生成的mask不一致"
        print(f"验证通过！")
    
    # 统计信息
    print(f"\n{'='*60}")
    print(f"生成完成！")
    print(f"{'='*60}")
    print(f"Mask形状: {sparse_mask.shape}")
    print(f"Mask维度: {mask_dims}")
    print(f"数据类型: {sparse_mask.dtype}")
    print(f"文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    
    # 统计可用点数量
    total_points = sparse_mask.size
    available_points = np.sum(sparse_mask == 1.0)
    print(f"总点数: {total_points}")
    print(f"可用点数: {available_points} ({available_points/total_points*100:.2f}%)")
    
    # 打印坐标信息
    print(f"\n坐标信息:")
    for coord_name, coord_data in coords.items():
        print(f"  {coord_name}: shape={coord_data.shape}, dtype={coord_data.dtype}")
    
    print(f"\n保存路径: {output_path}")
    print(f"{'='*60}\n")
    
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="生成用于训练的稀疏mask矩阵",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--data_path', type=str, required=True,help='输入数据文件路径(.nc格式)')
    parser.add_argument('--output_dir', type=str, default='./sparse_masks', help='输出目录路径(默认: ./sparse_masks)')
    parser.add_argument('--density', type=float, default=None, help='海洋点的有效密度，范围[0.1, 1.0](默认: None, 需配合--densities使用)')
    parser.add_argument('--densities', type=float, nargs='+', default=None, help='批量生成多个密度的mask，例如: --densities 0.1 0.3 0.5 0.7 1.0')
    parser.add_argument('--seed', type=int, default=42, help='随机种子(默认: 42)')
    parser.add_argument('--mask_name', type=str, default=None, help='自定义mask文件名')
    args = parser.parse_args()
    
    # 确定要生成的密度列表
    if args.densities is not None:
        densities = args.densities
    elif args.density is not None:
        densities = [args.density]
    else:
        # 默认生成一组常用密度的mask
        densities = [0.1, 0.3, 0.5, 0.7, 1.0]
        print(f"未指定密度，将生成默认密度: {densities}")
    
    # 批量生成
    generated_files = []
    for density in densities:
        try:
            # 如果是批量生成，忽略自定义文件名
            mask_name = args.mask_name if len(densities) == 1 else None
            
            output_path = generate_and_save_sparse_mask(
                data_path=args.data_path,
                output_dir=args.output_dir,
                density=density,
                random_seed=args.seed,
                mask_name=mask_name
            )
            generated_files.append(output_path)
            
        except Exception as e:
            print(f"\n错误: 生成密度{density}的mask时失败")
            print(f"错误信息: {str(e)}")
            continue
    
    # 总结
    if generated_files:
        print(f"\n{'='*60}")
        print(f"所有任务完成！共生成 {len(generated_files)} 个mask文件")
        print(f"{'='*60}")
        for i, file_path in enumerate(generated_files, 1):
            print(f"{i}. {file_path}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
