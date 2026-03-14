# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 15:24:47 2025

@author: Yang
"""
import os
import json
import numpy as np
import xarray as xr
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from dataloader_source import (
    create_train_val_dataloaders_from_multisource,
    maybe_prepare_cache,
)
import gin
import argparse
import ast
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


def train_model(
    train_loader,
    val_loader,
    region_models: dict,
    shared_param,
    lead_time,
    epochs,
    lr,
    patience,
    save_dir,
    device,
    spec_norm=None,
    spec_norm_bank=None,
    input_norm=None,
    region_name_lookup=None,
    default_region_name: str | None = None,
):
    logger.info("Starting Model Training with Performance Profiling")
    # Ensure all shells share device setting
    for m in region_models.values():
        m.to(device)
    shared_param.to(device)
    loss_func = nn.MSELoss(reduction='none')
    # Optimizer only over shared parameterization parameters
    optimizer = optim.AdamW(shared_param.parameters(), lr=lr, weight_decay=1e-5, betas=(0.9, 0.99))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_val_loss = float('inf')
    early_stop_counter = 0
    
    train_losses, val_losses, learning_rates = [], [], []

    profiler = Profiler(device=device)
    norm_mean = None
    norm_std = None
    norm_bank = None
    if spec_norm_bank is not None:
        norm_bank = {
            "mean": torch.clamp(spec_norm_bank["mean"], min=1e-8),
            "std": torch.clamp(spec_norm_bank["std"], min=1e-8),
        }
    elif spec_norm is not None:
        norm_mean = spec_norm["mean"].view(1, 1, 1, 1, 1, -1)
        norm_std = torch.clamp(spec_norm["std"], min=1e-8).view(1, 1, 1, 1, 1, -1)
    
    for epoch in range(epochs):
        for m in region_models.values():
            m.train()
        train_loss_sum = 0
        
        prefetcher = Prefetcher(train_loader, device)
        pbar = tqdm(prefetcher, desc=f"Epoch {epoch+1}/{epochs} [Train]", total=len(train_loader))
        
        for batch in pbar:
            if len(batch) == 7:
                spec_ini, forcings, bathy, spec_label, mask, sparse_mask, time_strs = batch
                region_ids = None
            else:
                spec_ini, forcings, bathy, spec_label, mask, sparse_mask, region_ids, time_strs = batch
            region_name = default_region_name
            if region_ids is not None and region_name_lookup is not None:
                if region_ids.dim() > 0:
                    if (region_ids != region_ids[0]).any():
                        raise RuntimeError("Batch contains mixed regions; RegionBatchSampler is expected to keep batches single-region.")
                    region_name = region_name_lookup[region_ids[0].item()]
                else:
                    region_name = region_name_lookup[region_ids.item()]
            model = region_models[region_name]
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
                if norm_bank is not None:
                    if region_ids is None:
                        raise RuntimeError("Region ids missing while spec_norm_bank is provided")
                    mean_b = norm_bank["mean"][region_ids]
                    std_b = norm_bank["std"][region_ids]
                    spec_output_rollout = (spec_output_rollout - mean_b) / std_b
                    spec_label = (spec_label - mean_b) / std_b
                elif norm_mean is not None and norm_std is not None:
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
            
            if region_name is not None:
                pbar.set_postfix(loss=f"{loss.item():.6f}",lr=f"{scheduler.get_last_lr()[0]:.1e}, region={region_name}")
            else:
                pbar.set_postfix(loss=f"{loss.item():.6f}",lr=f"{scheduler.get_last_lr()[0]:.1e}")
                
        profiler.report()

        epoch_train_loss = train_loss_sum / len(train_loader)

        # --- Validation (unchanged, outside profiler scope) ---
        for m in region_models.values():
            m.eval()
        val_loss_sum = 0
        with torch.no_grad():
            # For performance, validation set can also use Prefetcher
            val_prefetcher = Prefetcher(val_loader, device)
            for batch_v in val_prefetcher:
                if len(batch_v) == 7:
                    spec_ini_v, forcings_v, bathy_v, spec_label_v, mask_v, sparse_mask_v, time_strs_v = batch_v
                    region_ids_v = None
                else:
                    spec_ini_v, forcings_v, bathy_v, spec_label_v, mask_v, sparse_mask_v, region_ids_v, time_strs_v = batch_v
                region_name_v = default_region_name
                if region_ids_v is not None and region_name_lookup is not None:
                    if region_ids_v.dim() > 0:
                        if (region_ids_v != region_ids_v[0]).any():
                            raise RuntimeError("Val batch contains mixed regions; RegionBatchSampler is expected to keep batches single-region.")
                        region_name_v = region_name_lookup[region_ids_v[0].item()]
                    else:
                        region_name_v = region_name_lookup[region_ids_v.item()]
                model_v = region_models[region_name_v]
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
                    spec_next_v = model_v(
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
            torch.save(region_models[default_region_name].state_dict(), model_path)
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
    parser.add_argument('--spectrum-dir', type=str, default=None,
                       help='(Deprecated) Single spectrum directory; prefer --spectrum-dirs for multi-region training')
    parser.add_argument('--spectrum-dirs', type=str, default=None,
                       help='JSON dict mapping region -> spectrum root dir for multi-region training')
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
    parser.add_argument('--region-batch-sizes', type=str, default=None,
                       help='JSON dict mapping region -> batch size to override global batch size per region')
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
                       help='(Deprecated) Single per-frequency spectrum normalization NetCDF applied before loss')
    parser.add_argument('--spec-norm-paths', type=str, default=None,
                       help='JSON dict mapping region -> per-frequency spectrum normalization NetCDF')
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

    def _parse_json_mapping(raw_str: str | None, arg_name: str):
        if raw_str is None:
            return None
        try:
            mapping = json.loads(raw_str)
        except json.JSONDecodeError as exc:
            # Fallback: accept Python-literal style dicts (single quotes/newlines)
            try:
                mapping = ast.literal_eval(raw_str)
            except Exception:
                raise ValueError(f"Failed to parse {arg_name} as JSON dict: {exc}")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{arg_name} must be a non-empty JSON object")
        return mapping

    spectrum_dirs = _parse_json_mapping(args.spectrum_dirs, "spectrum-dirs")
    if spectrum_dirs is None and args.spectrum_dir:
        # fallback to single-region semantics; assign a default region name
        spectrum_dirs = {"default": args.spectrum_dir}
    if spectrum_dirs is None:
        raise ValueError("Please provide --spectrum-dirs (JSON dict) or --spectrum-dir")
    args.spectrum_dirs = spectrum_dirs

    spec_norm_paths = _parse_json_mapping(args.spec_norm_paths, "spec-norm-paths")
    if spec_norm_paths is None and args.spec_norm_path:
        spec_norm_paths = {next(iter(spectrum_dirs.keys())): args.spec_norm_path}

    region_batch_sizes = _parse_json_mapping(args.region_batch_sizes, "region-batch-sizes")
    cleaned_region_batch_sizes = None
    missing_region_batch_sizes: set[str] | None = None
    if region_batch_sizes is not None:
        if not isinstance(region_batch_sizes, dict) or not region_batch_sizes:
            raise ValueError("region-batch-sizes must be a non-empty mapping when provided")
        unknown = set(region_batch_sizes.keys()) - set(spectrum_dirs.keys())
        if unknown:
            raise ValueError(f"region-batch-sizes contains unknown regions: {unknown}")
        cleaned_region_batch_sizes = {}
        for rname, bs in region_batch_sizes.items():
            if not isinstance(bs, (int, float)):
                raise ValueError("region-batch-sizes values must be numeric")
            bs_int = int(bs)
            if bs_int <= 0:
                raise ValueError("region-batch-sizes values must be positive")
            cleaned_region_batch_sizes[rname] = bs_int
        missing_region_batch_sizes = set(spectrum_dirs.keys()) - set(cleaned_region_batch_sizes.keys())
    args.region_batch_sizes = cleaned_region_batch_sizes

    region_order = list(spectrum_dirs.keys())

    if spec_norm_paths is not None and set(spec_norm_paths.keys()) != set(spectrum_dirs.keys()):
        missing = set(spectrum_dirs.keys()) - set(spec_norm_paths.keys())
        extra = set(spec_norm_paths.keys()) - set(spectrum_dirs.keys())
        raise ValueError(f"spec-norm-paths keys must match spectrum-dirs keys. Missing={missing}, Extra={extra}")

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
    if args.region_batch_sizes:
        logger.info(f"Per-region batch sizes: {args.region_batch_sizes}")
        if missing_region_batch_sizes:
            logger.info(f"Regions using global batch size {args.batch_size}: {sorted(missing_region_batch_sizes)}")
    
    logger.info(f"Loading gin config from {args.config_file}")
    gin.clear_config()
    if args.config_file and os.path.exists(args.config_file):
        gin.parse_config_file(args.config_file)
        logger.info("Gin config loaded successfully")
    else:
        logger.warning(f"Gin config file not found: {args.config_file}")

    spec_norm_bank = None
    spec_norm = None
    if spec_norm_paths:
        mean_list = []
        std_list = []
        for name in region_order:
            params = load_spec_norm_params(spec_norm_paths[name], device)
            mean_list.append(params["mean"])
            std_list.append(params["std"])
            logger.info(f"Loaded spectrum normalization params for region {name} from {spec_norm_paths[name]}")
        spec_norm_bank = {
            "mean": torch.stack(mean_list, dim=0).view(len(mean_list), 1, 1, 1, 1, -1),
            "std": torch.stack(std_list, dim=0).view(len(std_list), 1, 1, 1, 1, -1),
            "region_names": region_order,
        }
    elif args.spec_norm_path:
        spec_norm = load_spec_norm_params(args.spec_norm_path, device)
        logger.info(f"Loaded spectrum normalization params from {args.spec_norm_path}")
    else:
        spec_norm = None
    
    # Source-data loaders (from raw spectrum + ERA5 wave/wind)
    train_loader, val_loader = create_train_val_dataloaders_from_multisource(
        spectrum_dirs=spectrum_dirs,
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
        region_order=region_order,
        region_batch_sizes=args.region_batch_sizes,
    )

    # Build cache once then switch loaders to cached npy-backed dataset for subsequent epochs
    train_loader, val_loader, ds_obj_cached = maybe_prepare_cache(args, train_loader, val_loader)
    ds_obj = ds_obj_cached if ds_obj_cached is not None else train_loader.dataset

    # Region metadata
    region_name_lookup = None
    if hasattr(ds_obj, "region_names"):
        region_name_lookup = list(getattr(ds_obj, "region_names"))
    default_region_name = region_name_lookup[0] if region_name_lookup else "default"

    region_lon_map = getattr(ds_obj, "region_lon_map", None)
    region_lat_map = getattr(ds_obj, "region_lat_map", None)
    if not region_lon_map or not region_lat_map:
        lon = getattr(ds_obj, "spec_lon", None)
        lat = getattr(ds_obj, "spec_lat", None)
        if lon is None or lat is None:
            raise ValueError("spec_lon/spec_lat not available from training dataset")
        region_lon_map = {default_region_name: lon}
        region_lat_map = {default_region_name: lat}

    theta = np.arange(7.5, 352.5 + 15, 15)
    freq = np.full(30, 0.03453) * (1.1 ** np.arange(0, 30))

    # Initialize shared parameterization and region shells
    logger.info("Initializing NeuralWave shells with shared parameterization...")
    base_model = NeuralWave()
    shared_param = getattr(base_model, "parameterization", None)
    if shared_param is None:
        raise ValueError("NeuralWave model does not expose a parameterization to share")

    # Load checkpoint first so shared_param carries restored weights
    if args.checkpoint is not None:
        state_dict = torch.load(args.checkpoint, map_location=device)
        base_model.load_state_dict(state_dict)
        logger.info(f"Loaded checkpoint into base shell from {args.checkpoint}.")

    base_state = base_model.state_dict()

    def _freeze_non_parameterization(model_obj, param_obj):
        shared_ids = {id(p) for p in param_obj.parameters()}
        for p in model_obj.parameters():
            if id(p) not in shared_ids:
                p.requires_grad = False

    # Guard: no other trainable params besides parameterization
    extra_trainables = [p for p in base_model.parameters() if p.requires_grad and id(p) not in {id(x) for x in shared_param.parameters()}]
    if extra_trainables:
        raise NotImplementedError("Detected trainable parameters outside shared parameterization; per-region shells not implemented for those modules.")

    region_models: dict[str, NeuralWave] = {}
    region_iter = region_name_lookup if region_name_lookup else list(region_lon_map.keys())
    for idx, region_name in enumerate(region_iter):
        if idx == 0:
            model_obj = base_model
        else:
            model_obj = NeuralWave()
            # Load base weights to keep non-parameterization parts aligned
            model_obj.load_state_dict(base_state, strict=False)
        # Share parameterization object across shells
        model_obj.parameterization = shared_param
        _freeze_non_parameterization(model_obj, shared_param)
        region_models[region_name] = model_obj

    logger.info("Setting wave environment parameters per region shell...")
    for rname, model_obj in region_models.items():
        lon_arr = region_lon_map[rname]
        lat_arr = region_lat_map[rname]
        logger.info(f"Region {rname}: Lon {len(lon_arr)}, Lat {len(lat_arr)}, Theta {len(theta)}, Freq {len(freq)}")
        model_obj.set_wave_environment(
            lon=torch.tensor(lon_arr, dtype=torch.float32, device=device),
            lat=torch.tensor(lat_arr, dtype=torch.float32, device=device),
            theta=torch.tensor(((180 - theta) % 360) * torch.pi / 180.0, dtype=torch.float32, device=device),
            freq=torch.tensor(freq, dtype=torch.float32, device=device),
        )

    input_norm = None
    if args.input_norm_path is not None:
        norm_path = os.path.abspath(args.input_norm_path)
        param = shared_param
        default_shell = region_models[default_region_name]
        if param is None or not hasattr(param, "compute_input_norm"):
            logger.info("Current parameterization does not support input normalization, skipping input_norm")
        else:
            if os.path.exists(norm_path):
                input_norm = load_input_norm(norm_path, device)
                logger.info(f"Loaded existing input normalization params: {norm_path}, mode={input_norm.get('mode', 'scale')}")
            else:
                logger.info(f"Normalization params not found, will compute and save to: {norm_path}")
                stats = param.compute_input_norm(train_loader, default_shell, device)
                if stats is NotImplemented:
                    logger.info("Current parameterization does not implement compute_input_norm, skipping input normalization")
                else:
                    if len(stats) == 3:
                        min_vals, scale, mode = stats
                        features = None
                    else:
                        min_vals, scale, mode, features = stats
                    save_input_norm(norm_path, scale, min_vals=min_vals, mode=mode, features=features)
                    input_norm = {"mode": mode, "scale": scale.to(device), "min": min_vals.to(device)}
                    if features is not None:
                        input_norm["features"] = features
                    logger.info(f"Computed and saved input normalization params: mode={mode}, features={features}")

    def _assert_parameterization_shared(shared_param_obj, models_dict):
        shared_ids = {id(p) for p in shared_param_obj.parameters()}
        for rname, model_obj in models_dict.items():
            param_obj = getattr(model_obj, "parameterization", None)
            if param_obj is None:
                raise RuntimeError(f"Region shell {rname} missing parameterization")
            param_ids = {id(p) for p in param_obj.parameters()}
            if param_ids != shared_ids:
                raise RuntimeError(f"Parameter sharing broken for region {rname}; compile aborted.")

    _assert_parameterization_shared(shared_param, region_models)

    if args.compile:
        compiled_models = {}
        for rname, model_obj in region_models.items():
            compiled_models[rname] = torch.compile(model_obj.to(device))
        region_models = compiled_models
        _assert_parameterization_shared(shared_param, region_models)
    else:
        for model_obj in region_models.values():
            model_obj.to(device)

    logger.info("Wave environment parameters set successfully")
    
    if args.freeze_classes:
        classes = [c.strip() for c in args.freeze_classes.split(',') if c.strip()]
        if classes:
            n_params, n_mods = set_trainable_by_class(
                model=region_models[default_region_name],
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
        region_models=region_models,
        shared_param=shared_param,
        lead_time=args.lead_time,
        epochs=args.epochs,
        lr=args.learning_rate,
        patience=args.patience,
        save_dir=args.save_dir,
        device=device,
        spec_norm=spec_norm if spec_norm_bank is None else None,
        spec_norm_bank=spec_norm_bank,
        input_norm=input_norm,
        region_name_lookup=region_name_lookup,
        default_region_name=default_region_name,
    )
 