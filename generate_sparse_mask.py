#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate sparse mask matrix for training

This script generates a sparse mask matrix to control training data density.
Main features:
1. Based on original land mask, randomly select a certain proportion of ocean points for training
2. Support setting effective density of ocean points (0.1-1.0)
3. Fix random seed for reproducibility
4. Save mask to nc file, preserving time, longitude, latitude and other coordinate info

Author: Yang
Created: 2025-10-23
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
    Create sparse ocean point mask matrix

    Args:
        land_mask: Original land mask, shape [T, W, H, 1] or [W, H, 1]
                  True/1 means land (unavailable), False/0 means ocean (available)
        density: Effective density of ocean points, range [0.1, 1.0]
                0.1 means only 10% of ocean points are used, 1.0 means all ocean points
        random_seed: Random seed for reproducibility

    Returns:
        sparse_mask: Sparse mask matrix, same shape as land_mask
                    1 means the point is available for training, 0 means unavailable
    """
    if not 0.1 <= density <= 1.0:
        raise ValueError(f"density must be in [0.1, 1.0], current value: {density}")

    # Set random seed
    np.random.seed(random_seed)
    
    # Ensure land_mask is boolean or 0/1 integer
    land_mask_bool = land_mask.astype(bool)
    
    # Initialize output mask, set all to 0 (unavailable) first
    sparse_mask = np.zeros_like(land_mask, dtype=np.float32)
    
    # Get shape
    original_shape = land_mask.shape
    
    # If 4D [T, W, H, 1], process each time step
    if len(original_shape) == 4:
        T, W, H, C = original_shape
        print(f"Processing 4D mask: [T={T}, W={W}, H={H}, C={C}]")
        
        for t in range(T):
            # Extract land mask for current time step
            current_land_mask = land_mask_bool[t, :, :, 0]
            
            # Find indices of all ocean points (where land mask is True)
            ocean_indices = np.argwhere(current_land_mask)
            num_ocean_points = len(ocean_indices)
            
            if num_ocean_points == 0:
                print(f"Warning: Time step {t} has no ocean points")
                continue
            
            # Calculate number of ocean points to select
            num_selected = int(np.ceil(num_ocean_points * density))
            
            # Randomly select ocean points
            selected_indices = np.random.choice(
                num_ocean_points, 
                size=num_selected, 
                replace=False
            )
            
            # Set selected ocean points to 1 (available)
            for idx in selected_indices:
                w, h = ocean_indices[idx]
                sparse_mask[t, w, h, 0] = 1.0
            
            if t == 0 or (t + 1) % 100 == 0:
                ocean_ratio = num_ocean_points / (W * H) * 100
                selected_ratio = num_selected / num_ocean_points * 100
                print(f"  Time step {t}: Ocean points={num_ocean_points} ({ocean_ratio:.1f}%), "
                      f"Selected={num_selected} ({selected_ratio:.1f}%)")

    # If 3D [W, H, 1], process directly
    elif len(original_shape) == 3:
        W, H, C = original_shape
        print(f"Processing 3D mask: [W={W}, H={H}, C={C}]")
        
        current_land_mask = land_mask_bool[:, :, 0]
        ocean_indices = np.argwhere(~current_land_mask)
        num_ocean_points = len(ocean_indices)
        
        if num_ocean_points == 0:
            raise ValueError("No ocean points found")
        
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
        print(f"  Ocean points={num_ocean_points} ({ocean_ratio:.1f}%), "
              f"Selected={num_selected} ({selected_ratio:.1f}%)")

    else:
        raise ValueError(f"Unsupported mask dimension: {original_shape}")
    
    return sparse_mask


def generate_and_save_sparse_mask(
    data_path: str,
    output_dir: str = "./sparse_masks",
    density: float = 1.0,
    random_seed: int = 42,
    mask_name: Optional[str] = None
) -> str:
    """
    Read land mask from dataset, generate sparse mask and save to local nc file

    Args:
        data_path: Path to data file containing original mask (.nc format)
        output_dir: Directory to save generated mask
        density: Effective density of ocean points
        random_seed: Random seed
        mask_name: Custom mask file name, auto-generated if None

    Returns:
        Path to saved mask file
    """
    print(f"\n{'='*60}")
    print(f"Generate sparse training mask")
    print(f"{'='*60}")
    print(f"Data path: {data_path}")
    print(f"Ocean point density: {density * 100:.1f}%")
    print(f"Random seed: {random_seed}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read mask and coordinate info from dataset
    print(f"\nReading dataset...")
    with xr.open_dataset(data_path) as ds:
        # Check if mask variable exists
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
