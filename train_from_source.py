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
from tqdm import tqdm
from dataloader_source import create_train_val_dataloaders_from_source, maybe_prepare_cache
import gin
import argparse
import random  # added
from utils.norm_utils import load_input_norm, save_input_norm

from HPC import Prefetcher, Profiler
from utils.logger import create_logger
from neuralwave import NeuralWave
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


def train_model(train_loader, val_loader, model, lead_time, epochs, lr, patience, save_dir, device, spec_norm=None, input_norm=None):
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
        
        prefetcher = Prefetcher(train_loader, device) if device.type == 'cuda' else train_loader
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
                        'input_norm': input_norm,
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

                # Distinguish between sparse_mask and mask: mask is for land and boundary conditions,
                # sparse_mask is for loss calculation, but mask is a subset of sparse_mask.
                # Both have True for ocean points and False for land points.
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

        # --- Validation (unchanged, outside profiler scope) ---
        model.eval()
        val_loss_sum = 0
        with torch.no_grad():
            # For performance, validation set can also use Prefetcher
            val_prefetcher = Prefetcher(val_loader, device) if device.type == 'cuda' else val_loader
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
                        'input_norm': input_norm,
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
                loss_mask_v = sparse_mask_v.unsqueeze(-1)
                # The validation set is not intended to be normalized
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
    parser.add_argument('--input-norm-path', type=str, default=None,
                        help='Path to parameterization input normalization stats (JSON). If provided and file exists, will load; if provided and missing, will compute and save; if None, skip input normalization')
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
    train_loader, val_loader, ds_obj_cached = maybe_prepare_cache(args, train_loader, val_loader)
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

    input_norm = None
    if args.input_norm_path is not None:
        norm_path = os.path.abspath(args.input_norm_path)
        param = getattr(model, "parameterization", None)
        if param is None or not hasattr(param, "compute_input_norm"):
            logger.info("Current parameterization does not support input normalization, skipping input_norm")
        else:
            if os.path.exists(norm_path):
                input_norm = load_input_norm(norm_path, device)
                logger.info(f"Loaded existing input normalization params: {norm_path}, mode={input_norm.get('mode', 'scale')}")
            else:
                logger.info(f"Normalization params not found, will compute and save to: {norm_path}")
                stats = param.compute_input_norm(train_loader, model, device)
                if stats is NotImplemented:
                    logger.info("Current parameterization does not implement compute_input_norm, skipping input normalization")
                else:
                    # Handle both MLP (min, scale, mode) and UNet (min, scale, mode, features) returns
                    if len(stats) == 3:
                        # MLP: (min_vals, scale, mode)
                        min_vals, scale, mode = stats
                        features = None
                    else:
                        # UNet: (min_vals, scale, mode, features)
                        min_vals, scale, mode, features = stats
                    
                    save_input_norm(norm_path, scale, min_vals=min_vals, mode=mode, features=features)
                    input_norm = {"mode": mode, "scale": scale.to(device), "min": min_vals.to(device)}
                    if features is not None:
                        input_norm["features"] = features
                    logger.info(f"Computed and saved input normalization params: mode={mode}, features={features}")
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
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        lead_time=args.lead_time,
        epochs=args.epochs,
        lr=args.learning_rate,
        patience=args.patience,
        save_dir=args.save_dir,
        device=device,
        spec_norm=spec_norm,
        input_norm=input_norm,
    )
 