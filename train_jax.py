# -*- coding: utf-8 -*-
"""CLI entrypoint for NeuralSWM JAX training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from dataloader_source_jax import create_dataloaders, create_npy_dataloaders, create_train_val_dataloaders_from_source, maybe_prepare_cache
from neuralwave_jax.architecture import DEFAULT_CONFIG_FILE, create_jax_model_from_gin
from physics_jax.integrator import CHECKPOINT_NONE, CHECKPOINT_PER_PHASE, CHECKPOINT_PER_STEP
from training.jax_training import (
    create_optimizer,
    restore_model_checkpoint,
    save_checkpoint,
    set_global_seed,
    supervised_rollout_count,
    supervised_rollout_steps,
    train_model,
    validate_lead_time_loss_interval,
)
from utils.jax_runtime import describe_jax_runtime
from utils.logger import create_logger
from visualization import create_training_summary_report


logger = create_logger()

_COORD_TOLERANCE = 1e-6


def _convert_longitude_values(values: np.ndarray, target_is_360: bool) -> np.ndarray:
    lon = np.asarray(values, dtype=np.float64)
    if target_is_360:
        converted = np.mod(lon, 360.0)
        converted = np.where(np.isclose(converted, 360.0, atol=_COORD_TOLERANCE, rtol=0.0), 0.0, converted)
    else:
        converted = ((lon + 180.0) % 360.0) - 180.0
    return converted.astype(np.float32)


def _rename_spatial_coords(ds: xr.Dataset) -> xr.Dataset:
    rename_map: dict[str, str] = {}
    if "longitude" in ds.coords and "lon" not in ds.coords:
        rename_map["longitude"] = "lon"
    if "latitude" in ds.coords and "lat" not in ds.coords:
        rename_map["latitude"] = "lat"
    if rename_map:
        ds = ds.rename(rename_map)
    return ds


def _coord_summary(label: str, values: np.ndarray) -> str:
    coords = np.asarray(values, dtype=np.float64)
    if coords.size == 0:
        return f"{label}: size=0"

    step = float(np.median(np.abs(np.diff(coords)))) if coords.size > 1 else 0.0
    order = "ascending" if coords.size <= 1 or coords[0] <= coords[-1] else "descending"
    return (
        f"{label}: size={coords.size}, first={coords[0]:.6f}, last={coords[-1]:.6f}, "
        f"min={float(np.min(coords)):.6f}, max={float(np.max(coords)):.6f}, step~={step:.6f}, order={order}"
    )


def _coverage_gaps(target_values: np.ndarray, norm_values: np.ndarray) -> tuple[float, float]:
    target_min = float(np.min(target_values))
    target_max = float(np.max(target_values))
    norm_min = float(np.min(norm_values))
    norm_max = float(np.max(norm_values))
    return max(norm_min - target_min, 0.0), max(target_max - norm_max, 0.0)


def _format_missing_values(values: list[float]) -> str:
    if not values:
        return "count=0"
    sample = ", ".join(f"{value:.6f}" for value in values[:5])
    if len(values) > 5:
        sample += ", ..."
    return f"count={len(values)}, sample=[{sample}]"


def _build_norm_grid_error(
    norm_path: str,
    spectrum_lon: np.ndarray,
    spectrum_lat: np.ndarray,
    norm_lon: np.ndarray,
    norm_lat: np.ndarray,
    *,
    reason: str,
    lon_gap: tuple[float, float] | None = None,
    lat_gap: tuple[float, float] | None = None,
    missing_lon: list[float] | None = None,
    missing_lat: list[float] | None = None,
) -> str:
    lines = [
        reason,
        f"Normalization file: {norm_path}",
        _coord_summary("Spectra lon", spectrum_lon),
        _coord_summary("Norm lon", norm_lon),
        _coord_summary("Spectra lat", spectrum_lat),
        _coord_summary("Norm lat", norm_lat),
    ]
    if lon_gap is not None:
        lines.append(f"Lon coverage gap (west, east): ({lon_gap[0]:.6f}, {lon_gap[1]:.6f})")
    if lat_gap is not None:
        lines.append(f"Lat coverage gap (south, north): ({lat_gap[0]:.6f}, {lat_gap[1]:.6f})")
    if missing_lon is not None:
        lines.append(f"Missing overlapping lon points: {_format_missing_values(missing_lon)}")
    if missing_lat is not None:
        lines.append(f"Missing overlapping lat points: {_format_missing_values(missing_lat)}")
    lines.append(
        "Either omit --spec-norm-path to train without spectrum normalization, or check that the norm nc fully covers "
        "and exactly matches the spectra lon/lat grid."
    )
    return "\n".join(lines)


def _match_coordinate_indices(target_values: np.ndarray, norm_values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    indices: list[int] = []
    missing: list[float] = []
    for value in np.asarray(target_values, dtype=np.float64):
        matches = np.flatnonzero(np.isclose(norm_values, value, atol=_COORD_TOLERANCE, rtol=0.0))
        if matches.size == 0:
            missing.append(float(value))
            continue
        indices.append(int(matches[0]))
    return np.asarray(indices, dtype=np.int64), missing


def _resolve_frequency_indices(ds: xr.Dataset, freq_dim: str, target_freq: np.ndarray | None, norm_path: str) -> np.ndarray:
    if target_freq is None:
        return np.arange(int(ds.sizes[freq_dim]), dtype=np.int64)

    target_freq = np.asarray(target_freq, dtype=np.float64)
    if "frequency_hz" in ds and ds["frequency_hz"].dims == (freq_dim,):
        norm_freq = np.asarray(ds["frequency_hz"].values, dtype=np.float64)
        indices, missing = _match_coordinate_indices(target_freq, norm_freq)
        if missing:
            raise ValueError(
                "Spectrum normalization frequencies do not match the training frequencies.\n"
                f"Normalization file: {norm_path}\n"
                f"Training frequency count={target_freq.size}, norm frequency count={norm_freq.size}\n"
                f"Missing overlapping frequency_hz points: {_format_missing_values(missing)}"
            )
        return indices

    norm_size = int(ds.sizes[freq_dim])
    if norm_size != target_freq.size:
        raise ValueError(
            "Spectrum normalization frequency count does not match the training frequencies.\n"
            f"Normalization file: {norm_path}\n"
            f"Training frequency count={target_freq.size}, norm frequency count={norm_size}"
        )
    return np.arange(norm_size, dtype=np.int64)


def _transform_spec_norm_for_spatial_plan(spec_norm: dict[str, Any] | None, spatial_plan) -> dict[str, Any] | None:
    if spec_norm is None or spatial_plan is None:
        return spec_norm

    mean = spec_norm.get("mean")
    std = spec_norm.get("std")
    if mean is None or std is None:
        raise ValueError("spec_norm must contain mean and std")
    if np.ndim(mean) != 3 or np.ndim(std) != 3:
        return spec_norm

    from utils.distributed import transform_spatial_array, transform_spatial_coordinates

    transformed = dict(spec_norm)
    transformed["mean"] = transform_spatial_array(mean, spatial_plan, (0, 1))
    transformed["std"] = transform_spatial_array(std, spatial_plan, (0, 1))

    lon = transformed.get("lon")
    lat = transformed.get("lat")
    if lon is not None and lat is not None:
        transformed["lon"], transformed["lat"] = transform_spatial_coordinates(lon, lat, spatial_plan)
    return transformed


def _load_spec_norm(
    path: str | None,
    *,
    spectrum_lon: np.ndarray | None = None,
    spectrum_lat: np.ndarray | None = None,
    target_freq: np.ndarray | None = None,
):
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(f"Spectrum normalization file not found: {path}")

    with xr.open_dataset(path) as opened_ds:
        ds = _rename_spatial_coords(opened_ds)
        if "freq_mean" not in ds or "freq_std" not in ds:
            raise ValueError("Spectrum normalization file missing 'freq_mean' or 'freq_std'")

        freq_mean_da = ds["freq_mean"]
        freq_std_da = ds["freq_std"]
        if freq_mean_da.dims != freq_std_da.dims:
            raise ValueError("Spectrum normalization mean/std dims do not match")

        freq_dims = [dim for dim in freq_mean_da.dims if dim not in {"lon", "lat"}]
        if len(freq_dims) != 1:
            raise ValueError(
                "Spectrum normalization file must contain exactly one frequency dimension; "
                f"got dims={freq_mean_da.dims}"
            )
        freq_dim = freq_dims[0]
        freq_indices = _resolve_frequency_indices(ds, freq_dim, target_freq, path)

        if {"lon", "lat"}.issubset(freq_mean_da.dims):
            if spectrum_lon is None or spectrum_lat is None:
                raise ValueError("Spatial spectrum normalization requires spectrum_lon and spectrum_lat")

            spectrum_lon = np.asarray(spectrum_lon, dtype=np.float64)
            spectrum_lat = np.asarray(spectrum_lat, dtype=np.float64)
            spatial_ds = ds
            norm_lon = np.asarray(spatial_ds["lon"].values, dtype=np.float64)
            target_is_360 = bool(spectrum_lon.size and np.nanmax(spectrum_lon) > 180.0)
            norm_is_360 = bool(norm_lon.size and np.nanmax(norm_lon) > 180.0)
            if norm_is_360 != target_is_360:
                spatial_ds = spatial_ds.assign_coords(lon=_convert_longitude_values(norm_lon, target_is_360)).sortby("lon")

            norm_lon = np.asarray(spatial_ds["lon"].values, dtype=np.float64)
            norm_lat = np.asarray(spatial_ds["lat"].values, dtype=np.float64)

            lon_gap = _coverage_gaps(spectrum_lon, norm_lon)
            lat_gap = _coverage_gaps(spectrum_lat, norm_lat)
            if any(gap > _COORD_TOLERANCE for gap in (*lon_gap, *lat_gap)):
                raise ValueError(
                    _build_norm_grid_error(
                        path,
                        spectrum_lon,
                        spectrum_lat,
                        norm_lon,
                        norm_lat,
                        reason="Training spectra grid falls outside the spectrum normalization grid.",
                        lon_gap=lon_gap,
                        lat_gap=lat_gap,
                    )
                )

            lon_indices, missing_lon = _match_coordinate_indices(spectrum_lon, norm_lon)
            lat_indices, missing_lat = _match_coordinate_indices(spectrum_lat, norm_lat)
            if missing_lon or missing_lat:
                raise ValueError(
                    _build_norm_grid_error(
                        path,
                        spectrum_lon,
                        spectrum_lat,
                        norm_lon,
                        norm_lat,
                        reason="Spectrum normalization grid must overlap the spectra grid at exact lon/lat points.",
                        missing_lon=missing_lon,
                        missing_lat=missing_lat,
                    )
                )

            freq_mean = spatial_ds["freq_mean"].transpose(freq_dim, "lat", "lon").values.astype(np.float32)
            freq_std = spatial_ds["freq_std"].transpose(freq_dim, "lat", "lon").values.astype(np.float32)
            freq_mean = freq_mean[freq_indices][:, lat_indices, :][:, :, lon_indices]
            freq_std = freq_std[freq_indices][:, lat_indices, :][:, :, lon_indices]

            mean = np.transpose(freq_mean, (2, 1, 0)).astype(np.float32)
            std = np.transpose(freq_std, (2, 1, 0)).astype(np.float32)
            return {
                "mean": mean,
                "std": np.where(std == 0, 1.0, std).astype(np.float32),
                "lon": spectrum_lon.astype(np.float32),
                "lat": spectrum_lat.astype(np.float32),
            }

        freq_mean = freq_mean_da.transpose(freq_dim).values.astype(np.float32)[freq_indices]
        freq_std = freq_std_da.transpose(freq_dim).values.astype(np.float32)[freq_indices]

    return {
        "mean": freq_mean,
        "std": np.where(freq_std == 0, 1.0, freq_std).astype(np.float32),
    }


def _load_input_norm(path: str | None):
    if path is None:
        return None
    if not os.path.exists(path):
        logger.warning(f"Input normalization file not found: {path}; proceeding without input_norm")
        return None

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if "scale" not in data:
        raise ValueError("input norm json missing 'scale' field")

    input_norm = {
        "mode": data.get("mode", "scale"),
        "scale": np.asarray(data["scale"], dtype=np.float32),
    }
    if "min" in data:
        input_norm["min"] = np.asarray(data["min"], dtype=np.float32)
    if "features" in data:
        input_norm["features"] = data["features"]
    return input_norm


def _parse_args():
    parser = argparse.ArgumentParser(description="NeuralSWM JAX training")
    parser.add_argument("--config-file", type=str, default=str(DEFAULT_CONFIG_FILE), help="Path to JAX gin config file")
    parser.add_argument("--data-mode", type=str, choices=["processed", "source"], default="processed", help="Training data mode")
    parser.add_argument("--data-path", type=str, default="./data/E2EWaveDataset_train.nc", help="Processed NetCDF training dataset")
    parser.add_argument("--npy-data-dir", type=str, default="./data/E2EWaveDataset_train_npy/", help="Directory for memmap .npy dataset")
    parser.add_argument("--use-npy", action="store_true", help="Use memory-mapped .npy dataset")
    parser.add_argument("--spectrum-dir", type=str, default=None, help="Root directory for raw/source spectrum files")
    parser.add_argument("--wave-nc", type=str, default=None, help="ERA5 wave NetCDF path for source mode")
    parser.add_argument("--wind-nc", type=str, default=None, help="ERA5 wind NetCDF path for source mode")
    parser.add_argument("--start-date", type=str, default=None, help="Training window start datetime for source mode")
    parser.add_argument("--end-date", type=str, default=None, help="Training window end datetime for source mode")
    parser.add_argument("--lon", type=float, nargs=2, metavar=("MIN", "MAX"), default=None, help="Continuous source-mode longitude bounds")
    parser.add_argument("--lat", type=float, nargs=2, metavar=("A", "B"), default=None, help="Source-mode latitude bounds; either order is accepted")
    parser.add_argument("--altimetry-nc", type=str, default=None, help="Single altimetry NetCDF containing swh observations")
    parser.add_argument(
        "--swh-weight",
        type=float,
        default=0.0,
        help="Weight of the observation-count-normalized altimetry Huber loss; 0 reports it without training on it",
    )
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save JAX checkpoints and history")
    parser.add_argument("--lead-time", type=int, default=3, help="Lead time for rollout training")
    parser.add_argument(
        "--lead-time-loss-interval",
        type=int,
        default=1,
        help=(
            "Supervise every N rollout steps while still advancing the full lead_time horizon. "
            "The final rollout step is always included."
        ),
    )
    parser.add_argument(
        "--sample-interval",
        type=int,
        default=1,
        help=(
            "Interval in hours between sample start times for source-mode training. "
            "Each sampled sequence still keeps hourly-continuous lead_time steps."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, default=5e-4, help="Initial learning rate")
    parser.add_argument("--lr-step-size", type=int, default=20, help="StepLR-compatible decay period in epochs")
    parser.add_argument("--lr-gamma", type=float, default=0.5, help="StepLR-compatible multiplicative decay factor")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--train-split-ratio", type=float, default=0.9, help="Train/val split ratio")
    parser.add_argument("--num-workers", type=int, default=8, help="Dataloader workers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Warm-start model weights from a JAX checkpoint; optimizer and LR schedule start fresh",
    )
    parser.add_argument(
        "--checkpoint-level",
        type=str,
        choices=[CHECKPOINT_NONE, CHECKPOINT_PER_STEP, CHECKPOINT_PER_PHASE],
        default=CHECKPOINT_NONE,
        help="Gradient rematerialization level for the physics integrator",
    )
    parser.add_argument(
        "--spec-norm-path",
        type=str,
        default=None,
        help=(
            "Path to spectrum normalization NetCDF. Spatial freq_mean/freq_std files are matched to the training "
            "lon/lat grid with strict coverage and exact point-overlap checks."
        ),
    )
    parser.add_argument("--input-norm-path", type=str, default=None, help="Path to parameterization input normalization stats JSON")
    parser.add_argument("--cache-root", type=str, default=None, help="Source-data cache root; default: <repo parent>/cache_from_source")
    parser.add_argument(
        "--no-source-cache",
        dest="use_source_cache",
        action="store_false",
        help="Disable source-data batch cache and stream raw files every epoch",
    )
    parser.set_defaults(use_source_cache=True)
    parser.add_argument("--mesh-shape", type=str, default="1", help="Device mesh shape for distributed training (e.g. '4' or '2,2')")
    parser.add_argument("--mesh-axes", type=str, default=None, help="Comma-separated mesh axis names (auto-derived if omitted)")
    parser.add_argument("--odd-grid-strategy", type=str, choices=["crop", "pad", "none"], default="crop", help="How distributed odd grids should be handled when the mesh requires divisible spatial sizes")
    parser.add_argument(
        "--device-prefetch-buffer",
        type=int,
        default=2,
        help="Number of already-staged batches to prefetch on a background thread; set 0 to disable",
    )
    args = parser.parse_args()
    args.lead_time_loss_interval = validate_lead_time_loss_interval(args.lead_time_loss_interval)
    if args.swh_weight < 0:
        parser.error("--swh-weight must be non-negative")
    if args.swh_weight > 0 and args.altimetry_nc is None:
        parser.error("positive --swh-weight requires --altimetry-nc")
    if args.data_mode != "source" and any(value is not None for value in (args.lon, args.lat, args.altimetry_nc)):
        parser.error("--lon, --lat and --altimetry-nc are only supported with --data-mode source")
    return args


def _load_coordinates(args):
    if args.data_mode == "source":
        theta = ((180.0 - np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)) % 360.0) * np.pi / 180.0
        freq = (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(0, 30))).astype(np.float32)
        return args._source_lon, args._source_lat, theta.astype(np.float32), freq

    if args.use_npy:
        base = Path(args.npy_data_dir)
        lon = np.load(base / "lon.npy")
        lat = np.load(base / "lat.npy")
        theta = np.load(base / "theta.npy")
        freq = np.load(base / "freq.npy")
        return lon, lat, theta, freq

    with xr.open_dataset(args.data_path) as ds:
        return (
            ds["lon"].values,
            ds["lat"].values,
            ds["directionNumber"].values,
            ds["frequencyNumber"].values,
        )


def _create_loaders(args):
    if args.data_mode == "source":
        if not all([args.spectrum_dir, args.wave_nc, args.wind_nc, args.start_date, args.end_date]):
            raise ValueError("source mode requires --spectrum-dir, --wave-nc, --wind-nc, --start-date and --end-date")
        train_loader, val_loader = create_train_val_dataloaders_from_source(
            spectrum_dir=args.spectrum_dir,
            wave_nc=args.wave_nc,
            wind_nc=args.wind_nc,
            start_date=args.start_date,
            end_date=args.end_date,
            lead_time=args.lead_time,
            sample_interval=args.sample_interval,
            batch_size=args.batch_size,
            train_split_ratio=args.train_split_ratio,
            num_workers=args.num_workers,
            seed=args.seed,
            lon=getattr(args, "lon", None),
            lat=getattr(args, "lat", None),
            altimetry_nc_path=getattr(args, "altimetry_nc", None),
        )
        source_dataset = train_loader.dataset
        if getattr(args, "use_source_cache", True):
            train_loader, val_loader, cached_dataset = maybe_prepare_cache(args, train_loader, val_loader)
            source_dataset = cached_dataset if cached_dataset is not None else train_loader.dataset
        else:
            logger.info("Source-data cache disabled; training will read raw files every epoch")
        args._source_lon = np.asarray(source_dataset.spec_lon, dtype=np.float32)
        args._source_lat = np.asarray(source_dataset.spec_lat, dtype=np.float32)
        return train_loader, val_loader

    if args.use_npy:
        return create_npy_dataloaders(
            processed_data_path=args.npy_data_dir,
            lead_time=args.lead_time,
            batch_size=args.batch_size,
            train_split_ratio=args.train_split_ratio,
            num_workers=args.num_workers,
            seed=args.seed,
        )

    return create_dataloaders(
        processed_data_path=args.data_path,
        lead_time=args.lead_time,
        batch_size=args.batch_size,
        train_split_ratio=args.train_split_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )


def _restore_training_model(model, checkpoint_dir, *, mesh=None):
    """Warm-start model weights without inheriting optimizer or LR state."""
    if mesh is None:
        return restore_model_checkpoint(model, checkpoint_dir)

    from utils.distributed_checkpoint import restore_distributed_model_checkpoint

    return restore_distributed_model_checkpoint(model, checkpoint_dir, mesh)


def main():
    args = _parse_args()
    set_global_seed(args.seed)
    supervised_steps = supervised_rollout_steps(args.lead_time, args.lead_time_loss_interval)

    if args.save_dir is None:
        args.save_dir = os.path.join("./saved_models_jax", Path(args.config_file).stem)
    os.makedirs(args.save_dir, exist_ok=True)

    logger.info(f"Training configuration: {vars(args)}")
    logger.info(
        "Rollout supervision: lead_time=%s, lead_time_loss_interval=%s, supervised_steps=%s, effective_supervised_steps=%s",
        args.lead_time,
        args.lead_time_loss_interval,
        supervised_steps,
        supervised_rollout_count(args.lead_time, args.lead_time_loss_interval),
    )
    train_loader, val_loader = _create_loaders(args)
    lon, lat, theta, freq = _load_coordinates(args)
    spec_norm = _load_spec_norm(
        args.spec_norm_path,
        spectrum_lon=np.asarray(lon, dtype=np.float32),
        spectrum_lat=np.asarray(lat, dtype=np.float32),
        target_freq=np.asarray(freq, dtype=np.float32),
    )
    input_norm = _load_input_norm(args.input_norm_path)

    if spec_norm is not None:
        logger.info("Loaded spectrum normalization params from %s with mean shape=%s", args.spec_norm_path, spec_norm["mean"].shape)
    if input_norm is not None:
        logger.info(f"Loaded input normalization params from {args.input_norm_path}")

    model = create_jax_model_from_gin(args.config_file)
    model.checkpoint_level = args.checkpoint_level
    model.set_wave_environment(
        lon=np.asarray(lon, dtype=np.float32),
        lat=np.asarray(lat, dtype=np.float32),
        theta=np.asarray(theta, dtype=np.float32),
        freq=np.asarray(freq, dtype=np.float32),
    )
    logger.info("Using integrator checkpoint_level=%s", args.checkpoint_level)

    optimizer, schedule = create_optimizer(
        model,
        learning_rate=args.learning_rate,
        step_size=args.lr_step_size,
        gamma=args.lr_gamma,
        steps_per_epoch=len(train_loader),
    )

    # ---- Distributed vs single-device ----
    is_distributed = args.mesh_shape.strip() != "1"

    if args.checkpoint_dir:
        if not is_distributed:
            _restore_training_model(model, args.checkpoint_dir)
            logger.info(
                "Restored model weights from %s; optimizer and LR schedule start fresh at %.6g",
                args.checkpoint_dir,
                args.learning_rate,
            )

    logger.info(describe_jax_runtime(model))

    if is_distributed:
        from training.distributed_training import distributed_train_model
        from utils.distributed import (
            replicate_model,
            resolve_odd_grid_strategy,
            setup_distributed,
            spatial_plan_kind,
            transform_model_spatial_metadata,
        )
        from utils.distributed_checkpoint import (
            save_distributed_checkpoint,
        )

        mesh, shardings = setup_distributed(args.mesh_shape, args.mesh_axes)
        batch_shardings = shardings["batch"]
        spatial_plan = resolve_odd_grid_strategy(
            (len(lon), len(lat)),
            mesh,
            args.odd_grid_strategy,
        )
        if spatial_plan is not None:
            transform_model_spatial_metadata(model, spatial_plan)
            spec_norm = _transform_spec_norm_for_spatial_plan(spec_norm, spatial_plan)
            if spatial_plan_kind(spatial_plan) == "crop":
                logger.info(
                    "Distributed spatial cropping enabled: original=%s cropped=%s",
                    spatial_plan.original_shape,
                    spatial_plan.cropped_shape,
                )
            else:
                logger.info(
                    "Distributed spatial padding enabled: original=%s padded=%s",
                    spatial_plan.original_shape,
                    spatial_plan.padded_shape,
                )
        else:
            logger.info("Distributed spatial transform not required for grid=%s", (len(lon), len(lat)))

        if args.checkpoint_dir:
            _restore_training_model(model, args.checkpoint_dir, mesh=mesh)
            logger.info(
                "Restored distributed model weights from %s; optimizer and LR schedule start fresh at %.6g",
                args.checkpoint_dir,
                args.learning_rate,
            )
            if spatial_plan is not None:
                transform_model_spatial_metadata(model, spatial_plan)
                replicate_model(model, mesh)
        else:
            replicate_model(model, mesh)

        best_checkpoint_dir = Path(args.save_dir) / "best_checkpoint"
        history = distributed_train_model(
            mesh=mesh,
            batch_shardings=batch_shardings,
            train_batches=train_loader,
            val_batches=val_loader,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            epochs=args.epochs,
            patience=args.patience,
            checkpoint_dir=best_checkpoint_dir,
            lead_time_loss_interval=args.lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=spec_norm,
            eval_spec_norm=None,
            spatial_plan=spatial_plan,
            device_prefetch_buffer=args.device_prefetch_buffer,
            swh_weight=args.swh_weight,
        )
        last_checkpoint_dir = Path(args.save_dir) / "last_checkpoint"
        save_distributed_checkpoint(model, optimizer, last_checkpoint_dir, mesh)
    else:
        best_checkpoint_dir = Path(args.save_dir) / "best_checkpoint"
        history = train_model(
            train_batches=train_loader,
            val_batches=val_loader,
            model=model,
            optimizer=optimizer,
            schedule=schedule,
            epochs=args.epochs,
            patience=args.patience,
            checkpoint_dir=best_checkpoint_dir,
            lead_time_loss_interval=args.lead_time_loss_interval,
            input_norm=input_norm,
            spec_norm=spec_norm,
            eval_spec_norm=None,
            device_prefetch_buffer=args.device_prefetch_buffer,
            swh_weight=args.swh_weight,
        )
        last_checkpoint_dir = Path(args.save_dir) / "last_checkpoint"
        save_checkpoint(model, optimizer, last_checkpoint_dir)

    history_path = Path(args.save_dir) / "training_history.json"
    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    visualization_dir = Path(args.save_dir) / "training_visualization"
    create_training_summary_report(
        train_losses=history["train_loss"],
        val_losses=history["val_loss"],
        learning_rates=history["learning_rate"],
        save_dir=str(visualization_dir),
        logger=logger,
        epoch_times=history.get("epoch_time_sec"),
        train_samples_per_sec=history.get("train_samples_per_sec"),
        val_samples_per_sec=history.get("val_samples_per_sec"),
    )

    logger.info(f"Best checkpoint saved to {best_checkpoint_dir}")
    logger.info(f"Last checkpoint saved to {last_checkpoint_dir}")
    logger.info(f"Training history saved to {history_path}")
    logger.info(f"Training visualization saved to {visualization_dir}")


if __name__ == "__main__":
    main()
