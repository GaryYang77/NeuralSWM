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
from dataloader_source import create_train_val_dataloaders_from_source
import gin
from datetime import datetime
from torch.profiler import profile, record_function, ProfilerActivity
import argparse
import random  # added
import json
import hashlib
import glob
from pathlib import Path

from HPC import Prefetcher, Profiler
from utils.logger import create_logger
from neuralwave import NeuralWave
from dataset import WaveSequenceDataset, WaveSequenceMemmapDataset
from visualization import create_training_summary_report

# Cached batch dataset: each item is a pre-saved batch (batch_size x ...)
class CachedBatchDataset(Dataset):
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

# Global reproducibility helpers (added)
def set_global_seed(seed: int, deterministic: bool = False):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    # For deterministic cuBLAS (must be set before certain CUDA ops)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Warn-only avoids hard errors if an op lacks a deterministic impl
        torch.use_deterministic_algorithms(True, warn_only=True)

def _seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

logger = create_logger()

# =========================
# Freeze/unfreeze helpers
# =========================
def _set_module_trainable(module: nn.Module, requires_grad: bool, set_eval: bool | None = None):
    for p in module.parameters(recurse=True):
        p.requires_grad = requires_grad
    if set_eval is None:
        set_eval = not requires_grad
    module.eval() if set_eval else module.train()

def set_trainable_by_class(
    model: nn.Module,
    class_names: list[str],
    requires_grad: bool,
    attr: str | None = None,
    set_eval: bool | None = None,
) -> tuple[int, int]:
    """
    按类名批量设置 requires_grad；如果提供 attr，则仅对该子模块生效。
    返回 (受影响的参数数量, 命中的模块数量)。
    """
    affected_params = 0
    hit_modules = 0
    class_set = set(class_names)
    for m in model.modules():
        if m.__class__.__name__ in class_set:
            target = m
            if attr is not None:
                if hasattr(m, attr) and isinstance(getattr(m, attr), nn.Module):
                    target = getattr(m, attr)
                else:
                    logger.warning(f"Module {m.__class__.__name__} has no submodule attr '{attr}', skip its attr freeze.")
                    continue
            _set_module_trainable(target, requires_grad, set_eval)
            affected_params += sum(p.numel() for p in target.parameters())
            hit_modules += 1
    return affected_params, hit_modules

def create_dataloaders(processed_data_path, lead_time, batch_size, train_split_ratio, num_workers, 
                       rescale_forcings=True, norm_stats_path="./data/data_validate_norm_stats.json", sparse_mask_path=None,
                       seed: int | None = None):  # added seed
    logger.info("Creating DataLoaders with Lazy Loading")
    with xr.open_dataset(processed_data_path) as ds:
        total_samples = ds.dims['batch']
    num_sequences = total_samples - lead_time
    all_indices = np.arange(num_sequences)
    np.random.shuffle(all_indices)
    split_idx = int(num_sequences * train_split_ratio)
    train_indices = all_indices[:split_idx]
    val_indices = all_indices[split_idx:]
    logger.info(f"Total sequences: {num_sequences}")
    logger.info(f"Train set size: {len(train_indices)}, Validation set size: {len(val_indices)}")
    
    train_dataset = WaveSequenceDataset(processed_data_path, train_indices, lead_time,
                                        rescale_forcings=rescale_forcings, norm_stats_path=norm_stats_path, sparse_mask_path=sparse_mask_path)
    val_dataset = WaveSequenceDataset(processed_data_path, val_indices, lead_time,
                                       rescale_forcings=rescale_forcings, norm_stats_path=norm_stats_path, sparse_mask_path=sparse_mask_path)

    # deterministic shuffling and worker seeds (added)
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator
    )
    logger.info("DataLoaders created successfully!")
    return train_loader, val_loader

def create_npy_dataloaders(processed_data_path, lead_time, batch_size, train_split_ratio, num_workers, seed: int | None = None):  # kept for compatibility
    logger.info("Creating DataLoaders with Memory-Mapped (.npy) Dataset")
    spec_shape = np.load(os.path.join(processed_data_path, 'wave_spectrum.npy'), mmap_mode='r').shape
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
    
    # deterministic shuffling and worker seeds (added)
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        worker_init_fn=_seed_worker, generator=generator
    )
    logger.info("DataLoaders created successfully!")
    return train_loader, val_loader


def _make_cache_dir(args) -> str:
    """Build a deterministic cache directory based on source data paths and date window."""
    # 缓存键只看数据路径/时间窗/lead_time（不含 gin 配置），在这些条件不变时会直接命中已有 cache，跳过重建。
    key = f"{args.spectrum_dir}|{args.wave_nc}|{args.wind_nc}|{args.start_date}|{args.end_date}|lead{args.lead_time}"
    key_hash = hashlib.md5(key.encode("utf-8")).hexdigest()[:10]  # 根据缓存建设置唯一哈希值作为目录
    base_root = _resolve_cache_root(getattr(args, "cache_root", None))
    return os.path.join(base_root, key_hash)


def _resolve_cache_root(cache_root: str | None) -> str:
    """Resolve cache root to an absolute path; default to repo parent/cache_from_source."""
    if cache_root:
        return os.path.abspath(cache_root)
    script_dir = Path(__file__).resolve().parent
    return str((script_dir.parent / "cache_from_source").resolve())


def _write_cache_batchwise(split_name: str, loader: DataLoader, cache_root: str) -> int:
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


def _maybe_prepare_cache(args, train_loader, val_loader):
    """If cache exists, load cached datasets; else build cache from source once, then return cached loaders."""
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
        train_loader_cached = DataLoader(train_ds, batch_size=None, shuffle=True, num_workers=train_loader.num_workers, pin_memory=True, worker_init_fn=_seed_worker)
        val_loader_cached = DataLoader(val_ds, batch_size=None, shuffle=False, num_workers=val_loader.num_workers, pin_memory=True, worker_init_fn=_seed_worker)
        return train_loader_cached, val_loader_cached, train_ds

    os.makedirs(cache_root, exist_ok=True)
    # Write cache for train/val
    train_batches = _write_cache_batchwise("train", train_loader, cache_root)
    val_batches = _write_cache_batchwise("val", val_loader, cache_root)
    build_meta(train_loader.dataset, os.path.join(cache_root, "train"), train_batches)
    build_meta(val_loader.dataset, os.path.join(cache_root, "val"), val_batches)

    train_ds = CachedBatchDataset(os.path.join(cache_root, "train"))
    val_ds = CachedBatchDataset(os.path.join(cache_root, "val"))
    train_loader_cached = DataLoader(train_ds, batch_size=None, shuffle=True, num_workers=train_loader.num_workers, pin_memory=True, worker_init_fn=_seed_worker)
    val_loader_cached = DataLoader(val_ds, batch_size=None, shuffle=False, num_workers=val_loader.num_workers, pin_memory=True, worker_init_fn=_seed_worker)
    return train_loader_cached, val_loader_cached, train_ds

def load_spec_norm_params(path: str | None, device: torch.device):
    """Load per-frequency spectrum normalization params (mean/std) from NetCDF."""
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Spectrum normalization file not found: {path}")
    with xr.open_dataset(path) as ds:
        if "freq_mean" not in ds or "freq_std" not in ds:
            raise ValueError("Spectrum normalization file missing 'freq_mean' or 'freq_std'")
        freq_mean = ds["freq_mean"].values.astype(np.float32)
        freq_std = ds["freq_std"].values.astype(np.float32)
    # avoid divide-by-zero; fallback std to 1.0 where needed
    freq_std = np.where(freq_std == 0, 1.0, freq_std)
    return {
        "mean": torch.tensor(freq_mean, dtype=torch.float32, device=device),
        "std": torch.tensor(freq_std, dtype=torch.float32, device=device),
    }


def train_model(train_loader, val_loader, model, lead_time, epochs, lr, patience, save_dir, device, spec_norm=None):
    logger.info("Starting Model Training with Performance Profiling")
    model.to(device)
    loss_func = nn.MSELoss(reduction='none')
    # optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5, betas=(0.9, 0.99))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_val_loss = float('inf')
    early_stop_counter = 0
    
    train_losses, val_losses, learning_rates = [], [], []

    profiler = Profiler(device=device)
    norm_mean = None
    norm_std = None
    if spec_norm is not None:
        norm_mean = spec_norm["mean"].view(1, 1, 1, 1, 1, -1)
        norm_std = torch.clamp(spec_norm["std"], min=1e-8).view(1, 1, 1, 1, 1, -1)
    
    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0
        
        prefetcher = Prefetcher(train_loader, device)
        pbar = tqdm(prefetcher, desc=f"Epoch {epoch+1}/{epochs} [Train]", total=len(train_loader))
        
        for i, (spec_ini, forcings, bathy, spec_label, mask, sparse_mask, time_strs) in enumerate(pbar):
            with profiler.profile("1. Data Loading"):
                spec_ini[torch.isnan(spec_ini)] = 0.0
                spec_label[torch.isnan(spec_label)] = 0.0
                spec_ini = spec_ini.squeeze(1)

            optimizer.zero_grad()

            with profiler.profile("2. Forward Pass"):
                spec_output_rollout = torch.zeros_like(spec_label, device=device)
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
                    step_mask = mask.squeeze(-1).squeeze(1).clone()
                    step_mask[boundary_condition.sum(dim=(-2,-1)) > 0] = 0
                    
                    spec_next = model(
                        spectra=spec_next,
                        environments=environments,
                        mask=step_mask,
                        boundary_condition=boundary_condition
                    )
                    spec_output_rollout[:, step] = spec_next

            with profiler.profile("3. Loss Calculation"):
                # add log-scale loss
                # epsilon = 1e-8
                # spec_output_rollout = torch.log10(spec_output_rollout + epsilon)
                # spec_label = torch.log10(spec_label + epsilon)
                loss_mask = sparse_mask.unsqueeze(-1)

                # Optional frequency-wise normalization before loss
                if norm_mean is not None and norm_std is not None:
                    spec_output_rollout = (spec_output_rollout - norm_mean) / norm_std
                    spec_label = (spec_label - norm_mean) / norm_std

                # 20251127: use simple weighted MSE Loss
                # diff = spec_output_for_loss - spec_label_for_loss
                # freq_weights = torch.ones(30, device=device)
                # freq_weights[0:10] = torch.logspace(5, 0, 10, device=device)
                # freq_weights[10:20] = 1.0
                # freq_weights[20:30] = torch.logspace(0, 5, 10, device=device)
                # weights = freq_weights.view(1,1,1,1,1,30)
                # weighted_sq_error = (diff ** 2) * weights
                # loss_ = torch.masked_select(weighted_sq_error, loss_mask).mean()

                # sparse_mask与mask进行区分，mask是陆地和边界条件的掩码，sparse_mask是用来计算损失的掩码，但是mask属于sparse_mask的子集。
                # 他们的true都是海洋点，false都是陆地点。
                loss = loss_func(torch.masked_select(spec_output_rollout, loss_mask), torch.masked_select(spec_label, loss_mask)).mean()
            
            train_loss_sum += loss.item()

            with profiler.profile("4. Backward Pass"):
                loss.backward()

            with profiler.profile("5. Optimizer Step"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            pbar.set_postfix(loss=f"{loss.item():.6f}",lr=f"{scheduler.get_last_lr()[0]:.1e}")
            
        profiler.report()

        epoch_train_loss = train_loss_sum / len(train_loader)

        # --- 验证部分 (保持不变，它不在 profiler 的监控范围内) ---
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            # 为了性能，验证集也可以用 Prefetcher
            val_prefetcher = Prefetcher(val_loader, device)
            for spec_ini_v, forcings_v, bathy_v, spec_label_v, mask_v, sparse_mask_v, time_strs_v in val_prefetcher:
                spec_ini_v[torch.isnan(spec_ini_v)] = 0.0
                spec_label_v[torch.isnan(spec_label_v)] = 0.0
                spec_ini_v = spec_ini_v.squeeze(1)

                spec_output_rollout_v = torch.zeros_like(spec_label_v, device=device)
                spec_next_v = spec_ini_v
                for step in range(lead_time):
                    environments_v = {
                        'depth': bathy_v[:, step].squeeze(-1),
                        'bathymetry': forcings_v[:, step, :, :, 0],
                        'wind_u': forcings_v[:, step, :, :, 1],
                        'wind_v': forcings_v[:, step, :, :, 2],
                    }
                    boundary_condition_v = spec_label_v[:, step].clone()
                    boundary_condition_v[:, 1:-1, 1:-1] = 0
                    step_mask_v = mask_v.squeeze(-1).squeeze(1).clone()
                    step_mask_v[boundary_condition_v.sum(dim=(-2,-1)) > 0] = 0
                    spec_next_v = model(
                        spectra=spec_next_v,
                        environments=environments_v,
                        mask=step_mask_v,
                        boundary_condition=boundary_condition_v
                    )
                    spec_output_rollout_v[:, step] = spec_next_v
                # sparse_mask与mask进行区分，mask是陆地和边界条件的掩码，sparse_mask是用来计算损失的掩码，但是mask属于sparse_mask的子集。
                # 他们的true都是海洋点，false都是陆地点。
                loss_mask_v = sparse_mask_v.unsqueeze(-1)
                # 验证集不打算进行归一化
                # if norm_mean is not None and norm_std is not None:
                #     spec_output_rollout_v = (spec_output_rollout_v - norm_mean) / norm_std
                #     spec_label_v = (spec_label_v - norm_mean) / norm_std

                loss_v = loss_func(torch.masked_select(spec_output_rollout_v, loss_mask_v), torch.masked_select(spec_label_v, loss_mask_v))
                loss_v = loss_v.mean()
                val_loss_sum += loss_v.item()

        epoch_val_loss = val_loss_sum / len(val_loader)
        
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)
        learning_rates.append(scheduler.get_last_lr()[0])
        logger.info(f"Epoch {epoch+1} Summary: Train Loss: {epoch_train_loss:.6f}, Val Loss: {epoch_val_loss:.6f}")
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            model_path = os.path.join(save_dir, 'best_model.pth')
            torch.save(model.state_dict(), model_path)
            logger.info(f"Validation loss improved to {best_val_loss:.6f}. Model saved to {model_path}")
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            logger.info(f"Validation loss did not improve. Early stopping counter: {early_stop_counter}/{patience}")
        if early_stop_counter >= patience:
            logger.info("Early stopping triggered.")
            break
        scheduler.step()

    logger.info(f"Training Finished! Best validation loss: {best_val_loss:.6f}")
    
    logger.info("Creating training visualization report...")
    visualization_dir = os.path.join(save_dir, "training_visualization")
    create_training_summary_report(
        train_losses=train_losses, val_losses=val_losses, learning_rates=learning_rates,
        save_dir=visualization_dir, logger=logger
    )
    return train_losses, val_losses, learning_rates

def parse_args():
    """Parse command line arguments for training configuration"""
    parser = argparse.ArgumentParser(description='Neural Wave Model Training')
    # Source data paths (raw spectrum + ERA5)
    parser.add_argument('--spectrum-dir', type=str, required=True,
                       help='Directory of spectrum NetCDF/GRIB files')
    parser.add_argument('--wave-nc', type=str, required=True,
                       help='Path to ERA5 wave NetCDF')
    parser.add_argument('--wind-nc', type=str, required=True,
                       help='Path to ERA5 wind NetCDF')
    parser.add_argument('--start-date', type=str, required=True,
                       help="Start datetime, e.g., '2022-01-03 00:00:00'")
    parser.add_argument('--end-date', type=str, required=True,
                       help="End datetime, e.g., '2022-01-07 23:00:00'")
    parser.add_argument('--config-file', type=str, default="./model_configs/model_cnnfusion.gin",
                       help='Path to gin configuration file')
    parser.add_argument('--save-dir', type=str, default=None,
                       help='Directory to save model (auto-generated if not specified)')

    # Training parameters
    parser.add_argument('--lead-time', type=int, default=3,
                       help='Lead time for prediction')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--learning-rate', type=float, default=5e-4,
                       help='Learning rate for optimizer')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--train-split-ratio', type=float, default=0.9,
                       help='Train/validation split ratio')
    parser.add_argument('--num-workers', type=int, default=8,
                       help='Number of workers for data loading')
    
    # Device configuration
    parser.add_argument('--device', type=str, default="cuda:1",
                       help='Device to use for training (e.g., cuda:0, cpu)')
    
    # Data processing parameters
    parser.add_argument('--rescale-forcings', action='store_true',
                       help='Use raw normalized forcing values')
    parser.add_argument('--norm-stats-path', type=str, default="./data/data_train_norm_stats.json",
                       help='Path to normalization statistics JSON file')
    parser.add_argument('--spec-norm-path', type=str, default=None,
                       help='Path to per-frequency spectrum normalization NetCDF (freq_mean/freq_std) applied before loss')
    parser.add_argument('--sparse-mask-path', type=str, default=None,
                       help='Path to sparse mask file (.nc) for training')
    # Reproducibility (added)
    parser.add_argument('--seed', type=int, default=42,
                        help='Global random seed for reproducibility')
    parser.add_argument('--deterministic', action='store_true',
                        help='Enable deterministic algorithms (may impact performance)')
    parser.add_argument('--checkpoint', type=str, default=None,
                    help='Checkpoint of pretrained network if Continue Training is needed.')
    parser.add_argument('--freeze-classes', type=str, default="",
                        help='Comma-separated class names to freeze (e.g., NeuralThetaTendency,NeuralKTendency,MLPParameterization). Empty = no freeze')
    parser.add_argument('--freeze-attr', type=str, default=None,
                        help="Optional submodule attribute name to freeze within matched classes (e.g., 'network'). If omitted, freeze the whole matched module")
    parser.add_argument('--compile', dest='compile', action='store_true', default=True,
                        help='Enable torch.compile for model (default: enabled)')
    parser.add_argument('--no-compile', dest='compile', action='store_false',
                        help='Disable torch.compile (fallback to eager)')
    parser.add_argument('--cache-root', type=str, default=None,
                        help='Cache root directory; default: <repo parent>/cache_from_source')
    
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    # Set seeds before any randomness (added)
    set_global_seed(args.seed, deterministic=args.deterministic)

    # Set up save directory
    if args.save_dir is None:
        config_name = os.path.splitext(os.path.basename(args.config_file))[0]
        args.save_dir = os.path.join("./saved_models", config_name)
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger = create_logger()
    logger.info(f"Using device: {device}")
    logger.info(f"Training configuration: {vars(args)}")
    logger.info(f"Seeding with seed={args.seed}, deterministic={args.deterministic}")  # added
    
    logger.info(f"Loading gin config from {args.config_file}")
    gin.clear_config()
    if args.config_file and os.path.exists(args.config_file):
        gin.parse_config_file(args.config_file)
        logger.info("Gin config loaded successfully")
    else:
        logger.warning(f"Gin config file not found: {args.config_file}")

    spec_norm = load_spec_norm_params(args.spec_norm_path, device) if args.spec_norm_path else None
    if spec_norm is not None:
        logger.info(f"Loaded spectrum normalization params from {args.spec_norm_path}")
    
    # Source-data loaders (from raw spectrum + ERA5 wave/wind)
    train_loader, val_loader = create_train_val_dataloaders_from_source(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        start_date=args.start_date,
        end_date=args.end_date,
        lead_time=args.lead_time,
        batch_size=args.batch_size,
        train_split_ratio=args.train_split_ratio,
        num_workers=args.num_workers,
        rescale_forcings=args.rescale_forcings,
        norm_stats_path=args.norm_stats_path,
        sparse_mask_path=args.sparse_mask_path,
        seed=args.seed,
    )

    # Build cache once then switch loaders to cached npy-backed dataset for subsequent epochs
    train_loader, val_loader, ds_obj_cached = _maybe_prepare_cache(args, train_loader, val_loader)
    ds_obj = ds_obj_cached if ds_obj_cached is not None else train_loader.dataset

    # Use dataset-exposed coordinates for environment setup
    lon = getattr(ds_obj, 'spec_lon', None)
    lat = getattr(ds_obj, 'spec_lat', None)
    if lon is None or lat is None:
        raise ValueError("spec_lon/spec_lat not available from training dataset")
    theta = np.arange(7.5, 352.5 + 15, 15)
    freq = np.full(30, 0.03453) * (1.1 ** np.arange(0, 30))
    
    logger.info(f"Dataset dimensions - Lon: {len(lon)}, Lat: {len(lat)}, Theta: {len(theta)}, Freq: {len(freq)}")
    
    logger.info("Initializing NeuralWave model...")
    model = NeuralWave()
    
    logger.info("Setting wave environment parameters...")
    model.set_wave_environment(
        lon=torch.tensor(lon, dtype=torch.float32, device=device),
        lat=torch.tensor(lat, dtype=torch.float32, device=device),
        theta=torch.tensor(((180 - theta) % 360) * torch.pi / 180.0, dtype=torch.float32, device=device),
        freq=torch.tensor(freq, dtype=torch.float32, device=device)
    )
    if args.compile:
        model = torch.compile(model.to(device))
    else:
        model = model.to(device)
    
    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict)
        logger.info(f"Loaded checkpoint from {args.checkpoint} to continue training.")
    logger.info("Wave environment parameters set successfully")
    
    if args.freeze_classes:
        # parse list
        classes = [c.strip() for c in args.freeze_classes.split(',') if c.strip()]
        if classes:
            n_params, n_mods = set_trainable_by_class(
                model=model,
                class_names=classes,
                requires_grad=False,
                attr=args.freeze_attr,
                set_eval=True,
            )
            logger.info(f"[Freeze] Frozen {n_params} params in {n_mods} modules. Classes={classes}, attr={args.freeze_attr}")
        else:
            logger.info("[Freeze] freeze-classes provided but empty after parsing; skip freezing.")
    train_model(
        train_loader=train_loader, val_loader=val_loader, model=model,
        lead_time=args.lead_time, epochs=args.epochs, lr=args.learning_rate,
        patience=args.patience, save_dir=args.save_dir, device=device, spec_norm=spec_norm,
    )
 