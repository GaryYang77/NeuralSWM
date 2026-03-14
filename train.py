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
import gin
from datetime import datetime
from torch.profiler import profile, record_function, ProfilerActivity
import argparse
import random  # added

from HPC import Prefetcher, Profiler
from utils.logger import create_logger
from neuralwave import NeuralWave
from dataset import WaveSequenceDataset, WaveSequenceMemmapDataset
from visualization import create_training_summary_report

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
    Batch set requires_grad by class name; if attr is provided, only applies to that submodule.
    Returns (number of affected parameters, number of hit modules).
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

def create_npy_dataloaders(processed_data_path, lead_time, batch_size, train_split_ratio, num_workers, seed: int | None = None):  # added seed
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

def train_model(train_loader, val_loader, model, lead_time, epochs, lr, patience, save_dir, device):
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
    
    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0
        
        prefetcher = Prefetcher(train_loader, device)
        pbar = tqdm(prefetcher, desc=f"Epoch {epoch+1}/{epochs} [Train]", total=len(train_loader))
        
        for i, (spec_ini, forcings, bathy, spec_label, mask, sparse_mask) in enumerate(pbar):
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
                # Distinguish between sparse_mask and mask: mask is for land and boundary conditions,
                # sparse_mask is for loss calculation, but mask is a subset of sparse_mask.
                # Both have True for ocean points and False for land points.
                loss_mask = sparse_mask.unsqueeze(-1).expand_as(spec_label)
                loss = loss_func(torch.masked_select(spec_output_rollout, loss_mask), torch.masked_select(spec_label, loss_mask))
                loss = loss.mean()
            
            train_loss_sum += loss.item()

            with profiler.profile("4. Backward Pass"):
                loss.backward()

            with profiler.profile("5. Optimizer Step"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            
            pbar.set_postfix(loss=f"{loss.item():.6f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")
            
        profiler.report()

        epoch_train_loss = train_loss_sum / len(train_loader)

        # --- Validation (unchanged, outside profiler scope) ---
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            # For performance, validation set can also use Prefetcher
            val_prefetcher = Prefetcher(val_loader, device)
            for spec_ini_v, forcings_v, bathy_v, spec_label_v, mask_v, sparse_mask_v in val_prefetcher:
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
                # Distinguish between sparse_mask and mask: mask is for land and boundary conditions,
                # sparse_mask is for loss calculation, but mask is a subset of sparse_mask.
                # Both have True for ocean points and False for land points.
                loss_mask_v = sparse_mask_v.unsqueeze(-1).expand_as(spec_label_v)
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
    
    # Data paths
    parser.add_argument('--data-path', type=str, default="./data/E2EWaveDataset_train.nc",
                       help='Path to processed data file (.nc)')
    parser.add_argument('--npy-data-dir', type=str, default="./data/E2EWaveDataset_train_npy/",
                       help='Path to memory-mapped data directory (.npy)')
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
    
    # Data loading method
    parser.add_argument('--use-npy', action='store_true',
                       help='Use memory-mapped .npy dataset instead of .nc')
    
    # Data processing parameters
    parser.add_argument('--rescale-forcings', action='store_true',
                       help='Use raw normalized forcing values')
    parser.add_argument('--norm-stats-path', type=str, default="./data/data_train_norm_stats.json",
                       help='Path to normalization statistics JSON file')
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
    
    # Choose data loading method
    if args.use_npy:
        train_loader, val_loader = create_npy_dataloaders(
            processed_data_path=args.npy_data_dir, lead_time=args.lead_time,
            batch_size=args.batch_size, train_split_ratio=args.train_split_ratio,
            num_workers=args.num_workers, seed=args.seed  # added
        )
        # Load dimensions from npy files
        spec_shape = np.load(os.path.join(args.npy_data_dir, 'wave_spectrum.npy'), mmap_mode='r').shape
        # Assume coordinate files exist
        lon = np.load(os.path.join(args.npy_data_dir, 'lon.npy'))
        lat = np.load(os.path.join(args.npy_data_dir, 'lat.npy'))
        theta = np.load(os.path.join(args.npy_data_dir, 'theta.npy'))
        freq = np.load(os.path.join(args.npy_data_dir, 'freq.npy'))
    else:
        train_loader, val_loader = create_dataloaders(
            processed_data_path=args.data_path, lead_time=args.lead_time,
            batch_size=args.batch_size, train_split_ratio=args.train_split_ratio,
            num_workers=args.num_workers, rescale_forcings=args.rescale_forcings,
            norm_stats_path=args.norm_stats_path,
            sparse_mask_path=args.sparse_mask_path,
            seed=args.seed  # added
        )
        logger.info("Loading dataset dimensions...")
        with xr.open_dataset(args.data_path) as ds:
            lon, lat, theta, freq = ds['lon'].values, ds['lat'].values, ds['directionNumber'].values, ds['frequencyNumber'].values
    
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
    model = torch.compile(model.to(device))  
    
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
        patience=args.patience, save_dir=args.save_dir, device=device
    )
