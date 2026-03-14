# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 15:24:47 2025

@author: Yang
"""

import os
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
import json

class WaveSequenceDataset(Dataset):
    """
    Custom PyTorch dataset that lazily loads data from NetCDF files on disk as needed.
    """
    def __init__(self, processed_data_path, indices, lead_time, rescale_forcings=True, 
                 norm_stats_path="./data/data_validate_norm_stats.json", sparse_mask_path=None):
        """
        Initialize dataset

        Args:
            processed_data_path: Path to processed data file
            indices: List of data indices
            lead_time: Prediction time steps
            rescale_forcings: Whether to rescale forcings
            norm_stats_path: Path to normalization statistics
            sparse_mask_path: Path to sparse mask file (optional). If provided, returns additional sparse_mask for training sampling control.
                            If None, sparse_mask will be equivalent to mask (land mask).
        """
        super().__init__()
        self.processed_data_path = processed_data_path
        self.indices = indices
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path
        
        # Print sparse mask usage info
        if sparse_mask_path is not None:
            print(f"Dataset will use sparse mask from: {sparse_mask_path}")
        else:
            print(f"Dataset will use land mask as sparse mask (no sparsity)")
        
        # Load normalization statistics (for denormalization if needed)
        self.norm_factors = None
        if not rescale_forcings:
            try:
                with open(norm_stats_path, 'r') as f:
                    self.norm_factors = json.load(f)
                print(f"Loaded normalization statistics from {norm_stats_path}")
            except (FileNotFoundError, json.JSONDecodeError) as e:
                print(f"Warning: Could not load normalization stats from {norm_stats_path}: {e}")
                print("Using raw normalized values instead.")
                self.norm_factors = None

    def _denormalize_forcings(self, forcings):
        """Denormalize forcing data"""
        if self.norm_factors is None:
            return forcings
        
        # forcings shape: [lead_time, W, H, 3] where 3 = [bathymetry, wind_u, wind_v]
        forcings_denorm = forcings.copy()
        forcings_denorm[:, :, :, 0] = (forcings[:, :, :, 0] - self.norm_factors['spectrum']['norm_mean']) / self.norm_factors['spectrum']['norm_std'] * self.norm_factors['bathymetry']['norm_std'] + self.norm_factors['bathymetry']['norm_mean']
        forcings_denorm[:, :, :, 1] = (forcings[:, :, :, 1] - self.norm_factors['spectrum']['norm_mean']) / self.norm_factors['spectrum']['norm_std'] * self.norm_factors['u_wind']['norm_std'] + self.norm_factors['u_wind']['norm_mean']
        forcings_denorm[:, :, :, 2] = (forcings[:, :, :, 2] - self.norm_factors['spectrum']['norm_mean']) / self.norm_factors['spectrum']['norm_std'] * self.norm_factors['v_wind']['norm_std'] + self.norm_factors['v_wind']['norm_mean']
        
        return forcings_denorm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # Each worker opens its own file handle
        with xr.open_dataset(self.processed_data_path) as ds:
            # Get start index of data to load in original dataset
            start_idx = self.indices[idx]
            
            # --- Load data sequence on demand ---
            # t0 时刻的谱作为输入
            spec_input = ds['wave_spectrum'].isel(batch=start_idx).values

            # t0 到 t_leadtime-1 的强迫场和水深
            forcings = ds['forcings'].isel(batch=slice(start_idx, start_idx + self.lead_time)).values
            bathy = ds['bathy'].isel(batch=slice(start_idx, start_idx + self.lead_time)).values

            # 如果需要反归一化强迫场数据
            if not self.rescale_forcings:
                forcings = self._denormalize_forcings(forcings)

            # t1 到 t_leadtime 的谱作为标签
            spec_label = ds['wave_spectrum'].isel(batch=slice(start_idx + 1, start_idx + 1 + self.lead_time)).values
            
            # 使用t0时刻的mask（陆地/海洋mask）
            mask = ds['mask'].isel(batch=start_idx).values
            
        # 读取sparse_mask（如果提供了sparse_mask_path）
        if self.sparse_mask_path is not None:
            with xr.open_dataset(self.sparse_mask_path) as sparse_ds:
                sparse_mask = sparse_ds['sparse_mask'].isel(batch=start_idx).values
        else:
            # 如果没有提供sparse_mask_path，使用mask作为sparse_mask
            sparse_mask = mask.copy()
        
        # 增加一个假的leadtime维度以保持一致性
        spec_input = np.expand_dims(spec_input, axis=0) # [1, W, H, D, F]
        mask = np.expand_dims(mask, axis=0) # [1, W, H, 1]
        sparse_mask = np.expand_dims(sparse_mask, axis=0) # [1, W, H, 1]
        
        return (
            torch.from_numpy(spec_input).float(),
            torch.from_numpy(forcings).float(),
            torch.from_numpy(bathy).float(),
            torch.from_numpy(spec_label).float(),
            torch.from_numpy(mask).bool(),
            torch.from_numpy(sparse_mask).bool()  # 新增：返回sparse_mask
        )

class WaveSequenceMemmapDataset(Dataset):
    """
    使用内存映射(memory mapping)从.npy文件高效读取数据。
    首先需要利用nc2npy.py将nc文件转换成.npy格式。
    """
    def __init__(self, npy_data_dir, indices, lead_time, rescale_forcings=True, 
                 norm_stats_path="data_validate_norm_stats.json", sparse_mask_path=None):
        """
        初始化数据集
        
        参数:
            npy_data_dir: npy数据文件目录
            indices: 数据索引列表
            lead_time: 预测的时间步长
            rescale_forcings: 是否对强迫场进行缩放
            norm_stats_path: 归一化统计信息路径
            sparse_mask_path: 稀疏mask文件路径（可选）。如果提供，将额外返回sparse_mask用于训练采样控制。
                            如果为None，则sparse_mask将等同于mask（陆地mask）。
        """
        super().__init__()
        self.npy_data_dir = npy_data_dir
        self.indices = indices
        self.lead_time = lead_time
        self.rescale_forcings = rescale_forcings
        self.sparse_mask_path = sparse_mask_path
        
        # Print sparse mask usage info
        if sparse_mask_path is not None:
            print(f"Dataset will use sparse mask from: {sparse_mask_path}")
        else:
            print(f"Dataset will use land mask as sparse mask (no sparsity)")
        
        # Load normalization statistics (for denormalization if needed)
        self.norm_factors = None
        if not rescale_forcings:
            try:
                with open(norm_stats_path, 'r') as f:
                    self.norm_factors = json.load(f)
                print(f"Loaded normalization statistics from {norm_stats_path}")
            except (FileNotFoundError, json.JSONDecodeError) as e:
                print(f"Warning: Could not load normalization stats from {norm_stats_path}: {e}")
                print("Using raw normalized values instead.")
                self.norm_factors = None

    def _denormalize_forcings(self, forcings):
        """Denormalize forcing data"""
        if self.norm_factors is None:
            return forcings
        
        # forcings shape: [lead_time, W, H, 3] where 3 = [bathymetry, wind_u, wind_v]
        forcings_denorm = forcings.copy()
        forcings_denorm[:, :, :, 0] = (forcings[:, :, :, 0] - self.norm_factors['spectrum']['norm_mean']) / self.norm_factors['spectrum']['norm_std'] * self.norm_factors['bathymetry']['norm_std'] + self.norm_factors['bathymetry']['norm_mean']
        forcings_denorm[:, :, :, 1] = (forcings[:, :, :, 1] - self.norm_factors['spectrum']['norm_mean']) / self.norm_factors['spectrum']['norm_std'] * self.norm_factors['u_wind']['norm_std'] + self.norm_factors['u_wind']['norm_mean']
        forcings_denorm[:, :, :, 2] = (forcings[:, :, :, 2] - self.norm_factors['spectrum']['norm_mean']) / self.norm_factors['spectrum']['norm_std'] * self.norm_factors['v_wind']['norm_std'] + self.norm_factors['v_wind']['norm_mean']
        
        return forcings_denorm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        # 获取在原始数据集中的起始索引
        start_idx = self.indices[idx]
        
        # --- 进行切片操作 ---
        spec_input = self.spec_data[start_idx]
        forcings = self.forcings_data[start_idx : start_idx + self.lead_time]
        bathy = self.bathy_data[start_idx : start_idx + self.lead_time]
        spec_label = self.spec_data[start_idx + 1 : start_idx + 1 + self.lead_time]
        
        # 使用原始mask（陆地/海洋mask）
        mask = self.mask_data[start_idx]
        
        # 读取sparse_mask（如果提供了sparse_mask_path）
        if self.sparse_mask_path is not None:
            with xr.open_dataset(self.sparse_mask_path) as sparse_ds:
                sparse_mask = sparse_ds['sparse_mask'].isel(batch=start_idx).values
        else:
            # 如果没有提供sparse_mask_path，使用mask作为sparse_mask
            sparse_mask = mask.copy()

        # 如果需要反归一化强迫场数据
        if not self.rescale_forcings:
            forcings = self._denormalize_forcings(forcings)

        # 增加一个假的leadtime维度以保持一致性
        spec_input = np.expand_dims(spec_input, axis=0)
        mask = np.expand_dims(mask, axis=0)
        sparse_mask = np.expand_dims(sparse_mask, axis=0)
        
        # 将 numpy 数组转换为 torch 张量。
        # 注意：这里会发生一次内存拷贝，从 numpy 数组 (可能在 OS 缓存中) 拷贝到 PyTorch 张量。
        # 但这仍然远快于每次都从文件中解析数据。
        return (
            torch.from_numpy(spec_input.copy()).float(),
            torch.from_numpy(forcings.copy()).float(),
            torch.from_numpy(bathy.copy()).float(),
            torch.from_numpy(spec_label.copy()).float(),
            torch.from_numpy(mask.copy()).bool(),
            torch.from_numpy(sparse_mask.copy()).bool()  # 新增：返回sparse_mask
        )

if __name__ == "__main__":
    # 训练参数
    LEAD_TIME = 3
    BATCH_SIZE = 4
    NUM_WORKERS = 4
    TRAIN_SPLIT_RATIO = 0.9

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PROCESSED_DATA_FILE = "./legacy/test_data/E2EWaveDataset.nc" 

    print(f"--- Loading Data From: {PROCESSED_DATA_FILE} ---")

    try:
        # 打开数据集获取总样本数
        with xr.open_dataset(PROCESSED_DATA_FILE) as ds:
            num_samples = ds.dims['batch']
        print(f"Total samples in the dataset: {num_samples}")

        # 创建有效索引，确保序列不会超出数据集范围
        valid_indices = np.arange(num_samples - LEAD_TIME)

        # 分割训练集和验证集
        train_size = int(len(valid_indices) * TRAIN_SPLIT_RATIO)
        train_indices = valid_indices[:train_size]
        val_indices = valid_indices[train_size:]

        # 创建数据集实例
        train_dataset = WaveSequenceDataset(
            processed_data_path=PROCESSED_DATA_FILE,
            indices=train_indices,
            lead_time=LEAD_TIME,
            sparse_mask_path="./sparse_masks/sparse_mask_density100_seed42.nc"  # 示例稀疏mask路径
        )
        
        print(f"Created training dataset with {len(train_dataset)} samples.")

        # 创建DataLoader
        # 注意：如果 BATCH_SIZE 大于样本数，DataLoader只会产生一个批次
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True  # 如果使用GPU，这可以加速数据传输
        )

        print("\n--- Verifying DataLoader Output ---")
        # 从DataLoader获取一个批次的数据
        spec_input, forcings, bathy, spec_label, mask, sparse_mask = next(iter(train_loader))

        # 打印形状以进行验证
        print("Batch loaded successfully!")
        print(f"Input Spectrum Shape: {spec_input.shape}")
        print(f"Forcings Shape:       {forcings.shape}")
        print(f"Bathymetry Shape:     {bathy.shape}")
        print(f"Label Spectrum Shape: {spec_label.shape}")
        print(f"Mask Shape:           {mask.shape}")
        print(f"Sparse Mask Shape:    {sparse_mask.shape}")

    except FileNotFoundError:
        print(f"Error: Processed data file not found at '{PROCESSED_DATA_FILE}'")
        print("Please ensure the file path is correct and the data exists.")
    except StopIteration:
        print("DataLoader is empty. This might happen if the dataset has no valid samples or is smaller than the batch size.")
    except Exception as e:
        import traceback
        print(f"An unexpected error occurred: {e}")
        traceback.print_exc()
