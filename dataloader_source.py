from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import xarray as xr
from dataset_source import WaveSequenceDataset, WaveInferDataset
from dataset import WaveSequenceDataset as ProcessedWaveSequenceDataset, WaveSequenceMemmapDataset
from utils.logger import create_logger
import os
import torch
import random
import json
import hashlib
import glob
from pathlib import Path


def _seed_worker(worker_id: int):
    """Seed numpy/random for each worker to keep shuffling deterministic when a generator is set."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


logger = create_logger()


class CachedBatchDataset(torch.utils.data.Dataset):
    """Dataset wrapper for cached batch-wise NPZ files."""

    def __init__(self, cache_dir: str):
        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Missing cache metadata at {meta_path}")
        with open(meta_path, "r") as f:
            meta = json.load(f)
        self.spec_lon = np.array(meta.get("spec_lon", []))
        self.spec_lat = np.array(meta.get("spec_lat", []))
        self.num_batches = int(meta.get("num_batches", 0))

        self.batch_files = sorted(glob.glob(os.path.join(cache_dir, "batch_*.npz")))
        if len(self.batch_files) != self.num_batches:
            raise RuntimeError("Cached batch files count mismatch or incomplete")

    def __len__(self):
        return self.num_batches

    def __getitem__(self, idx):
        data = np.load(self.batch_files[idx])
        spec_b = data["spec"]
        forc_b = data["forcings"]
        bathy_b = data["bathy"]
        label_b = data["label"]
        mask_b = data["mask"]
        sparse_b = data["sparse"]
        return (
            torch.from_numpy(spec_b).float(),
            torch.from_numpy(forc_b).float(),
            torch.from_numpy(bathy_b).float(),
            torch.from_numpy(label_b).float(),
            torch.from_numpy(mask_b).bool(),
            torch.from_numpy(sparse_b).bool(),
            None,
        )

def create_raw_dataloaders(
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date, end_date,
    lead_time,
    batch_size,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None
):
    # 时间轴
    time_index = pd.date_range(start=start_date, end=end_date, freq='H')
    total_samples = len(time_index) - lead_time
    
    # TODO: 这里加一个可以batch之间按顺序的时候进行跳步的选项，或者新开一个dataset和loader。
    
    # 索引
    indices = np.arange(total_samples)
    # np.random.shuffle(indices)
    
    split = int(len(indices) * 0.9)
    train_idx = indices[:split]
    val_idx = indices[split:]
    
    # Dataset
    train_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path
    )
    
    val_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path
    )
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader


def create_dataloaders(
    processed_data_path,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=True,
    norm_stats_path="./data/data_validate_norm_stats.json",
    sparse_mask_path=None,
    seed: int | None = None,
):
    """Create train/val loaders for preprocessed NetCDF dataset (lazy loading)."""
    logger.info("Creating DataLoaders with Lazy Loading")
    with xr.open_dataset(processed_data_path) as ds:
        total_samples = ds.dims["batch"]
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences)
    np.random.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]
    logger.info(f"Total sequences: {num_sequences}")
    logger.info(f"Train set size: {len(train_indices)}, Validation set size: {len(val_indices)}")

    train_dataset = ProcessedWaveSequenceDataset(
        processed_data_path,
        train_indices,
        lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )
    val_dataset = ProcessedWaveSequenceDataset(
        processed_data_path,
        val_indices,
        lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    logger.info("DataLoaders created successfully!")
    return train_loader, val_loader


def create_npy_dataloaders(
    processed_data_path,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    seed: int | None = None,
):
    """Create train/val loaders for memmap .npy dataset."""
    logger.info("Creating DataLoaders with Memory-Mapped (.npy) Dataset")
    spec_shape = np.load(os.path.join(processed_data_path, "wave_spectrum.npy"), mmap_mode="r").shape
    total_samples = spec_shape[0]
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences)
    np.random.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]
    logger.info(f"Total sequences: {num_sequences}")
    logger.info(f"Train set size: {len(train_indices)}, Validation set size: {len(val_indices)}")

    train_dataset = WaveSequenceMemmapDataset(processed_data_path, train_indices, lead_time)
    val_dataset = WaveSequenceMemmapDataset(processed_data_path, val_indices, lead_time)

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    logger.info("DataLoaders created successfully!")
    return train_loader, val_loader


def create_train_val_dataloaders_from_source(
    spectrum_dir,
    wave_nc,
    wind_nc,
    start_date,
    end_date,
    lead_time,
    batch_size,
    train_split_ratio,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
    seed: int | None = None,
):
    """Create train/val loaders directly from source spectra and ERA5 wave/wind.

    Splits temporal indices by ratio, keeps ordering (no shuffling of indices across split),
    but enables shuffling within train loader. Deterministic seeding optional.
    """
    time_index = pd.date_range(start=start_date, end=end_date, freq='H')
    total_samples = len(time_index) - lead_time
    if total_samples <= 0:
        raise ValueError("time range too short for given lead_time")

    all_indices = np.arange(total_samples)
    split_idx = int(total_samples * train_split_ratio)
    train_idx = all_indices[:split_idx]
    val_idx = all_indices[split_idx:]

    train_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=train_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )
    val_ds = WaveSequenceDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=val_idx,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    return train_loader, val_loader


def _resolve_cache_root(cache_root: str | None) -> str:
    """Resolve cache root to an absolute path; default to repo parent/cache_from_source."""
    if cache_root:
        return os.path.abspath(cache_root)
    script_dir = Path(__file__).resolve().parent
    return str((script_dir.parent / "cache_from_source").resolve())


def _make_cache_dir(args) -> str:
    """Build a deterministic cache directory based on source data paths and date window."""
    key = f"{args.spectrum_dir}|{args.wave_nc}|{args.wind_nc}|{args.start_date}|{args.end_date}|lead{args.lead_time}"
    # 保持 batch_size=8 时复用旧缓存；非 8 则区分缓存
    if getattr(args, "batch_size", 8) != 8:
        key += f"|bs{args.batch_size}"
    key_hash = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]
    base_root = _resolve_cache_root(getattr(args, "cache_root", None))
    return os.path.join(base_root, key_hash)


def _write_cache_batchwise(split_name: str, loader: DataLoader, cache_root: str) -> int:
    """Persist one full epoch of a loader into batch-wise NPZ files."""
    split_dir = os.path.join(cache_root, split_name)
    os.makedirs(split_dir, exist_ok=True)
    write_loader = DataLoader(loader.dataset, batch_size=loader.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    count = 0
    for batch_idx, batch in enumerate(write_loader):
        spec_b, forc_b, bathy_b, spec_label_b, mask_b, sparse_b, _ = batch
        np.savez(
            os.path.join(split_dir, f"batch_{batch_idx}.npz"),
            spec=spec_b.numpy(),
            forcings=forc_b.numpy(),
            bathy=bathy_b.numpy(),
            label=spec_label_b.numpy(),
            mask=mask_b.numpy(),
            sparse=sparse_b.numpy(),
        )
        count += 1
    return count


def maybe_prepare_cache(args, train_loader, val_loader):
    """Load cached datasets if present; otherwise build cache once and return cached loaders."""
    cache_root = _make_cache_dir(args)
    train_meta = os.path.join(cache_root, "train", "meta.json")
    val_meta = os.path.join(cache_root, "val", "meta.json")

    def build_meta(ds_obj, split_dir, num_batches: int):
        meta = {
            "spec_lon": np.asarray(getattr(ds_obj, "spec_lon", []), dtype=float).tolist(),
            "spec_lat": np.asarray(getattr(ds_obj, "spec_lat", []), dtype=float).tolist(),
            "num_batches": num_batches,
        }
        with open(os.path.join(split_dir, "meta.json"), "w") as f:
            json.dump(meta, f)

    if os.path.exists(train_meta) and os.path.exists(val_meta):
        train_ds = CachedBatchDataset(os.path.join(cache_root, "train"))
        val_ds = CachedBatchDataset(os.path.join(cache_root, "val"))
        train_loader_cached = DataLoader(
            train_ds,
            batch_size=None,
            shuffle=True,
            num_workers=train_loader.num_workers,
            pin_memory=True,
            worker_init_fn=_seed_worker,
        )
        val_loader_cached = DataLoader(
            val_ds,
            batch_size=None,
            shuffle=False,
            num_workers=val_loader.num_workers,
            pin_memory=True,
            worker_init_fn=_seed_worker,
        )
        return train_loader_cached, val_loader_cached, train_ds

    os.makedirs(cache_root, exist_ok=True)
    train_batches = _write_cache_batchwise("train", train_loader, cache_root)
    val_batches = _write_cache_batchwise("val", val_loader, cache_root)
    build_meta(train_loader.dataset, os.path.join(cache_root, "train"), train_batches)
    build_meta(val_loader.dataset, os.path.join(cache_root, "val"), val_batches)

    train_ds = CachedBatchDataset(os.path.join(cache_root, "train"))
    val_ds = CachedBatchDataset(os.path.join(cache_root, "val"))
    train_loader_cached = DataLoader(
        train_ds,
        batch_size=None,
        shuffle=True,
        num_workers=train_loader.num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
    )
    val_loader_cached = DataLoader(
        val_ds,
        batch_size=None,
        shuffle=False,
        num_workers=val_loader.num_workers,
        pin_memory=True,
        worker_init_fn=_seed_worker,
    )
    return train_loader_cached, val_loader_cached, train_ds

def create_infer_dataloader(
    spectrum_dir,
    wave_nc,
    wind_nc,
    sample_indices,
    time_index,
    lead_time,
    batch_size,
    num_workers,
    rescale_forcings=False,
    norm_stats_path=None,
    sparse_mask_path=None,
):
    """Create an inference DataLoader using WaveInferDataset with non-contiguous indices."""
    ds = WaveInferDataset(
        spectrum_root_dir=spectrum_dir,
        wave_nc_path=wave_nc,
        wind_nc_path=wind_nc,
        indices=sample_indices,
        time_index=time_index,
        lead_time=lead_time,
        rescale_forcings=rescale_forcings,
        norm_stats_path=norm_stats_path,
        sparse_mask_path=sparse_mask_path,
    )

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return loader

if __name__ == "__main__":
    import sys
    import time
    
    print("="*50)
    print("开始测试 NeuralWave Dataset (On-the-fly Mode)")
    print("="*50)

    # --- 1. 配置路径 (请根据您的实际环境确认) ---
    # 假设脚本运行目录是 D:\GaryYang77\DataCollectionAndPreprocess\ 或类似
    
    # GRIB 文件夹根目录
    SPEC_DIR = "./data_window/SouthChinaSea/" 
    
    # 原始 ERA5 NC 文件路径
    WAVE_NC_FILE = "./data_window/SouthChinaSea/nc_source_data/ERA5_2022_wave_fujian.nc"
    WIND_NC_FILE = "./data_window/SouthChinaSea/nc_source_data/ERA5_2022_wind_fujian.nc"
    # 统计文件 (如果 rescale_forcings=False, 这个文件可以不存在，传 None 即可)
    # 建议先运行 cal_stats_raw.py 生成这个文件
    # STATS_FILE = "./data/raw_stats.json"
    
    # 测试参数
    BATCH_SIZE = 8
    LEAD_TIME = 3  # 预测未来 12 小时
    NUM_WORKERS = 0 # 【调试关键】设置为0可以在主进程中运行，报错信息更直观
    
    # 时间范围 (选取 2022 年 1 月的前几天进行快速测试)
    START_DATE = '2022-01-03 00:00:00'
    END_DATE = '2022-01-07 23:00:00'

    # --- 2. 创建 DataLoader ---
    try:
        print(f"\n正在创建 Loader...")
        print(f" - Wave Source: {WAVE_NC_FILE}")
        print(f" - Wind Source: {WIND_NC_FILE}")
        
        train_loader, val_loader = create_raw_dataloaders(
            spectrum_dir=SPEC_DIR,
            wave_nc=WAVE_NC_FILE,
            wind_nc=WIND_NC_FILE,
            start_date=START_DATE,
            end_date=END_DATE,
            lead_time=LEAD_TIME,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            rescale_forcings=False, # 先测试不归一化的原始数据
            norm_stats_path= None
        )
        print("Loader 创建成功！")
        
    except Exception as e:
        print(f"Loader 创建失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # --- 3. 迭代测试 (取一个 Batch) ---
    print("\n正在尝试读取第一个 Batch 数据 (这可能需要几秒钟读取 GRIB)...")
    t0 = time.time()
    
    try:
        # 从 train_loader 中获取第一个 batch
        for batch_idx, batch_data in enumerate(train_loader):
            # 解包数据
            # Dataset 返回: (spec_input, forcings, bathy, spec_label, mask, sparse_mask)
            spec_input, forcings, bathy, spec_label, mask, sparse_mask, batch_time_strs = batch_data
            
            t1 = time.time()
            print(f"Batch 读取完成，耗时: {t1 - t0:.2f} 秒")
            
            print("-" * 30)
            print(f"Batch Size: {BATCH_SIZE}")
            print(f"Lead Time:  {LEAD_TIME}")
            print("-" * 30)
            
            # --- 4. 打印维度形状检查 ---
            print(">>> Tensor Shapes check:")
            
            # [Batch, 1, Lon, Lat, Dir, Freq]
            print(f"1. Spec Input (t0):    {spec_input.shape}") 
            
            # [Batch, LeadTime, Lon, Lat, 3] (3 = Bathy, U, V)
            print(f"2. Forcings (Features):{forcings.shape}")   
            
            # [Batch, LeadTime, Lon, Lat]
            print(f"3. Bathy (Raw slice):  {bathy.shape}")      
            
            # [Batch, LeadTime, Lon, Lat, Dir, Freq]
            print(f"4. Spec Label (Target):{spec_label.shape}") 
            
            # [Batch, 1, Lon, Lat, 1]
            print(f"5. Mask (Static):      {mask.shape}")       
            
            # [Batch, 1, Lon, Lat, 1]
            print(f"6. Sparse Mask:        {sparse_mask.shape}")
            
            # 7. Time Info
            print(f"7. Time Info Shape:    {len(batch_time_strs)} (Batch Size) x {len(batch_time_strs)} (Lead Time)")
            print(f"   Time_info:      {batch_time_strs}") 
            
            print("-" * 30)
            
            # --- 5. 数值有效性检查 ---
            print(">>> Data Validity check:")
            
            # 检查是否有 NaN
            has_nan = torch.isnan(spec_input).any() or torch.isnan(forcings).any()
            print(f" - Contains NaN?       {'YES (Warning!)' if has_nan else 'No'}")
            
            # 检查 Mask 有效点数量
            ocean_points = mask.sum()
            print(f" - Ocean Points count: {ocean_points.item()} / {mask.numel()} pixels")
            
            # 检查数值范围 (简单的物理意义检查)
            print(f" - Bathy Range (m):    Min={bathy.min():.2f}, Max={bathy.max():.2f}")
            print(f" - Wind U Range (m/s): Min={forcings[..., 1].min():.2f}, Max={forcings[..., 1].max():.2f}")
            print(f" - Spectrum Max val:   {spec_input.max():.6f}")
            
            # 检查时间维度是否匹配
            # Forcings 的时间维应该是 lead_time
            if forcings.shape[1] == LEAD_TIME:
                print(" - Temporal Dimension: Correct (Matches Lead Time)")
            else:
                print(f" - Temporal Dimension: INCORRECT! Expected {LEAD_TIME}, got {forcings.shape[1]}")

            print("="*50)
            print("测试通过！Dataset 逻辑正常。")
            break # 只测一个 batch

    except Exception as e:
        print(f"\n读取 Batch 时发生错误: {e}")
        import traceback
        traceback.print_exc()