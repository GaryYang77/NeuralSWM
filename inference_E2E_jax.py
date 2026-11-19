# -*- coding: utf-8 -*-
"""CLI entrypoint for JAX streaming E2E inference.

Supports a three-layer concurrent pipeline (mirrors the Torch implementation):

    Prefetch Thread  : [Load_0]       [Load_2]
    Main Thread (XLA):       [Infer_0][D2H]    [Infer_1][D2H]
    PostProc Pool    :                     [RMSE+IWP+Save_0]

Controlled via ``--pre-workers``, ``--pre-queue-size``, ``--post-workers``,
``--post-queue-size``, and ``--eval`` CLI flags.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from dataset_source_jax import (
    NETCDF_IO_LOCK,
    CachedStepWiseDataProvider,
    E2EPrecacheBuilder,
    StepWiseDataProvider,
    find_e2e_pre_cache_dir,
    resolve_e2e_pre_cache_dir,
)
from inference import (
    align_to_model_device,
    compute_stokes_drift_vector_jax,
    compute_wave_parameters_pair_and_nan_jax,
    create_inference_model,
    device_to_host,
    infer_single_step_compiled,
    place_step_data,
)
from inference.jax_core import fast_stokes_drift, precompute_stokes_weights, StokesCache
from inference.jax_streaming import AsyncPostProcessor, EvalMonitor, StepDataPrefetcher
from neuralwave_jax.architecture import DEFAULT_CONFIG_FILE
from utils.jax_runtime import describe_jax_runtime
from utils.logger import create_logger


logger = create_logger()

# NC (HDF5) access is process-global; serialize reads/writes across streaming threads.
_nc_io_lock = NETCDF_IO_LOCK


# ---------------------------------------------------------------------------
#  Inference helpers
# ---------------------------------------------------------------------------

def _default_theta_deg() -> np.ndarray:
    return np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)


def _default_freq() -> np.ndarray:
    return (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(0, 30))).astype(np.float32)


def _load_input_norm(path: str | None):
    if path is None:
        return None
    if not os.path.exists(path):
        logger.warning(f"Input normalization file not found: {path}; proceeding without input_norm")
        return None
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    input_norm = {
        "mode": data.get("mode", "scale"),
        "scale": np.asarray(data["scale"], dtype=np.float32),
    }
    if "min" in data:
        input_norm["min"] = np.asarray(data["min"], dtype=np.float32)
    if "features" in data:
        input_norm["features"] = data["features"]
    return input_norm


def _parse_output_params(output_params: str | None) -> set[str] | None:
    if output_params is None:
        return None
    parts = [item.strip().lower() for item in output_params.split(",") if item.strip()]
    return set(parts) if parts else None


def _resolve_output_params(output_params: set[str] | None) -> set[str] | None:
    if output_params is None:
        return None
    resolved = set()
    for item in output_params:
        if item in {"stokes", "stokes_drift", "stokes_drift_vector"}:
            resolved.update({"stokes_u", "stokes_v"})
        else:
            resolved.add(item)
    return resolved


def _rmse_masked(pred: np.ndarray, label: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool) & (~np.isnan(pred)) & (~np.isnan(label))
    if not np.any(valid):
        return float("nan")
    return float(np.sqrt(np.mean((pred[valid] - label[valid]) ** 2)))


def _circular_rmse_deg_masked(pred_deg: np.ndarray, label_deg: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool)
    pr = np.deg2rad(pred_deg)
    lr = np.deg2rad(label_deg)
    cos_d = np.clip(np.cos(pr) * np.cos(lr) + np.sin(pr) * np.sin(lr), -1.0, 1.0)
    delta_deg = np.rad2deg(np.arccos(cos_d))
    valid = valid & (~np.isnan(delta_deg))
    if not np.any(valid):
        return float("nan")
    return float(np.sqrt(np.mean(delta_deg[valid] ** 2)))


# ---------------------------------------------------------------------------
#  I/O helpers (thread-safe where noted)
# ---------------------------------------------------------------------------

def _save_checkpoint_spectrum(spec_next: np.ndarray, timestamp: pd.Timestamp, ds_info: dict[str, np.ndarray], results_dir: str) -> Path:
    if spec_next.ndim == 5:
        spec_next = spec_next[0]
    dataset = xr.Dataset(
        {"spectrum": (("lon", "lat", "direction", "frequency"), spec_next)},
        coords={
            "lon": ds_info["lon"],
            "lat": ds_info["lat"],
            "direction": ds_info["theta"],
            "frequency": ds_info["freq"],
        },
    )
    dataset.attrs["timestamp"] = str(timestamp)
    output_path = Path(results_dir) / "checkpoint_spectra" / f"DWS_{timestamp.strftime('%Y%m%d_%H')}.nc"
    try:
        with _nc_io_lock:
            dataset.to_netcdf(output_path)
    finally:
        dataset.close()
    return output_path


def _load_checkpoint_spectrum(path: str) -> tuple[jnp.ndarray, pd.Timestamp]:
    with _nc_io_lock:
        dataset = xr.open_dataset(path)
        try:
            spec = dataset["spectrum"].values.astype(np.float32)
            timestamp = pd.Timestamp(dataset.attrs.get("timestamp", "")) if dataset.attrs.get("timestamp") else None
        finally:
            dataset.close()
    if timestamp is None or str(timestamp) == "NaT":
        stem = Path(path).stem
        date_part, hour_part = stem.replace("DWS_", "").split("_")
        timestamp = pd.Timestamp(f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {hour_part}:00:00")
    return jnp.asarray(spec[None, ...]), timestamp


def _as_metadata_array(value, dtype=np.float32) -> np.ndarray:
    return np.asarray(value, dtype=dtype)


def _iwp_npz_metadata(timestamp: pd.Timestamp, ds_info: dict[str, np.ndarray], params_to_save: list[str], prefix: str) -> dict:
    lon = np.asarray(ds_info["lon"], dtype=np.float32)
    lat = np.asarray(ds_info["lat"], dtype=np.float32)
    freq = np.asarray(ds_info["freq"], dtype=np.float32)
    direction = np.asarray(ds_info["theta"], dtype=np.float32)
    return {
        "timestamp": str(timestamp),
        "kind": prefix,
        "dims": ["lon", "lat"],
        "params": list(params_to_save),
        "coords": {
            "lon": {"size": int(lon.size), "min": float(np.nanmin(lon)), "max": float(np.nanmax(lon))},
            "lat": {"size": int(lat.size), "min": float(np.nanmin(lat)), "max": float(np.nanmax(lat))},
            "frequency": {"size": int(freq.size), "min": float(np.nanmin(freq)), "max": float(np.nanmax(freq))},
            "direction": {"size": int(direction.size), "min": float(np.nanmin(direction)), "max": float(np.nanmax(direction))},
        },
        "units": {
            "lon": "degrees_east",
            "lat": "degrees_north",
            "frequency": "Hz",
            "direction": "degrees",
        },
    }


def _save_iwp(dataset_dict: dict[str, np.ndarray], mask: np.ndarray, timestamp: pd.Timestamp, ds_info: dict[str, np.ndarray], results_dir: str, prefix: str, output_params: set[str] | None, save_as: str) -> Path:
    params_to_save = sorted(dataset_dict.keys()) if output_params is None else [item for item in sorted(output_params) if item in dataset_dict]
    if save_as == "npz":
        output_path = Path(results_dir) / "integral_parameters" / prefix / f"IWP_{timestamp.strftime('%Y%m%d_%H')}.npz"
        metadata = _iwp_npz_metadata(timestamp, ds_info, params_to_save, prefix)
        np.savez(
            output_path,
            **{key: dataset_dict[key] for key in params_to_save},
            mask=mask,
            lon=_as_metadata_array(ds_info["lon"]),
            lat=_as_metadata_array(ds_info["lat"]),
            freq=_as_metadata_array(ds_info["freq"]),
            frequency=_as_metadata_array(ds_info["freq"]),
            direction=_as_metadata_array(ds_info["theta"]),
            theta=_as_metadata_array(ds_info["theta"]),
            timestamp=np.asarray(str(timestamp)),
            metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        )
        return output_path

    dataset = xr.Dataset(
        {**{key: (("lon", "lat"), dataset_dict[key]) for key in params_to_save}, "mask": (("lon", "lat"), mask.astype(np.uint8))},
        coords={"lon": ds_info["lon"], "lat": ds_info["lat"]},
    )
    output_path = Path(results_dir) / "integral_parameters" / prefix / f"IWP_{timestamp.strftime('%Y%m%d_%H')}.nc"
    try:
        with _nc_io_lock:
            dataset.to_netcdf(output_path)
    finally:
        dataset.close()
    return output_path


def _setup_directories(results_dir: str) -> None:
    for subdir in (
        "checkpoint_spectra",
        os.path.join("integral_parameters", "prediction"),
        os.path.join("integral_parameters", "label"),
        "metrics",
    ):
        os.makedirs(os.path.join(results_dir, subdir), exist_ok=True)


def _copy_host_tree(value):
    """Return a thread-private copy of host-side post-processing inputs."""
    if isinstance(value, dict):
        return {key: _copy_host_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        copied_items = tuple(_copy_host_tree(item) for item in value)
        if hasattr(value, "_fields"):
            return type(value)(*copied_items)
        return copied_items
    if isinstance(value, list):
        return [_copy_host_tree(item) for item in value]
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "__array__"):
        return np.array(value, copy=True)
    return value


# ---------------------------------------------------------------------------
#  Post-processing (one step) – safe to call from worker threads
# ---------------------------------------------------------------------------

def _postprocess_one_step(
    *,
    pred_params_host: dict[str, np.ndarray],
    label_params_host: dict[str, np.ndarray],
    spec_pred_np: np.ndarray | None,
    mask_host: np.ndarray,
    current_time: pd.Timestamp,
    step_idx: int,
    total_steps: int,
    has_nan: bool,
    ds_info: dict[str, np.ndarray],
    results_dir: str,
    resolved_output: set[str] | None,
    iwp_save_interval: int,
    save_iwp_label: bool,
    save_as: str,
    save_checkpoint: bool,
    stokes_cache: StokesCache | None,
) -> dict:
    """Single-step post-processing: RMSE + optional Stokes + file saves.

    Designed to be submitted to ``AsyncPostProcessor``; all inputs are
    host-side NumPy arrays (no device references).
    """
    swh_rmse = _rmse_masked(pred_params_host["swh"][0], label_params_host["swh"][0], mask_host)
    mwd_rmse = _circular_rmse_deg_masked(pred_params_host["mwd"][0], label_params_host["mwd"][0], mask_host)
    mwp_rmse = _rmse_masked(pred_params_host["mwp"][0], label_params_host["mwp"][0], mask_host)

    should_save_iwp = iwp_save_interval > 0 and (step_idx % iwp_save_interval == 0 or step_idx == total_steps - 1)

    # Stokes drift via cached weights (cheap matrix multiply, no Newton)
    if should_save_iwp and stokes_cache is not None and spec_pred_np is not None:
        stokes = fast_stokes_drift(spec_pred_np, stokes_cache)
        pred_params_host = {**pred_params_host, "stokes_u": stokes["stokes_u"], "stokes_v": stokes["stokes_v"]}

    if should_save_iwp:
        _save_iwp(
            {key: value[0] if value.ndim > 2 else value for key, value in pred_params_host.items()},
            mask_host,
            current_time,
            ds_info,
            results_dir,
            "prediction",
            resolved_output,
            save_as,
        )
        if save_iwp_label:
            _save_iwp(
                {key: value[0] if value.ndim > 2 else value for key, value in label_params_host.items()},
                mask_host,
                current_time,
                ds_info,
                results_dir,
                "label",
                resolved_output,
                save_as,
            )

    if save_checkpoint and spec_pred_np is not None:
        _save_checkpoint_spectrum(spec_pred_np, current_time, ds_info, results_dir)

    return {
        "time": str(current_time),
        "step": step_idx,
        "swh_rmse_m": swh_rmse,
        "mwd_rmse_deg": mwd_rmse,
        "mwp_rmse_s": mwp_rmse,
        "has_nan": has_nan,
    }


# ---------------------------------------------------------------------------
#  Argument parser
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(description="NeuralWave JAX E2E inference")
    # ---- model / data ----
    parser.add_argument("--config-file", type=str, default=str(DEFAULT_CONFIG_FILE), help="Path to JAX gin config file")
    parser.add_argument("--checkpoint-dir", type=str, required=True, help="JAX checkpoint directory or Torch .pt/.pth checkpoint file")
    parser.add_argument("--spectrum-dir", type=str, required=True)
    parser.add_argument("--wave-nc", type=str, required=True)
    parser.add_argument("--wind-nc", type=str, required=True)
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    parser.add_argument("--results-dir", type=str, required=True)
    # ---- E2E specific ----
    parser.add_argument("--checkpoint-time", type=str, default=None)
    parser.add_argument("--checkpoint-ini-state", type=str, default=None)
    parser.add_argument("--iwp-save-interval", type=int, default=24)
    parser.add_argument("--save-iwp-label", action="store_true")
    parser.add_argument("--save-as", choices=["nc", "npz"], default="npz")
    parser.add_argument("--input-norm-path", type=str, default=None)
    parser.add_argument("--output-params", type=str, default="swh,mwd,mwp")
    # ---- E2E pre-cache ----
    parser.add_argument(
        "--pre-cache-path",
        type=str,
        default=None,
        help=(
            "E2E hourly NPZ pre-cache path. For inference, a directory with manifest.json "
            "is used exactly; otherwise the path is treated as a cache root for auto-discovery. "
            "With --build-pre-cache, this is the exact output cache directory."
        ),
    )
    parser.add_argument("--build-pre-cache", action="store_true", help="Build the requested E2E pre-cache before inference")
    parser.add_argument("--force-rebuild-pre-cache", action="store_true", help="Overwrite an existing E2E pre-cache when building")

    pre = parser.add_argument_group("Pre · Input loading")
    pre.add_argument("--pre-workers", type=int, default=1, help="Workers preparing complete hourly inputs")
    pre.add_argument("--pre-queue-size", type=int, default=2, help="Maximum ready hourly inputs waiting for inference")
    pre.add_argument("--spectrum-read-workers", type=int, default=0, help="Processes reading disjoint chunks within each NC spectrum (0 uses the serial reader)")
    pre.add_argument(
        "--era5-read-block-size", type=int, default=24,
        help="Maximum adjacent ERA5 time steps read into memory per field (1 reads one step at a time)",
    )
    pre.add_argument("--era5-prefetch", action="store_true", help="Prepare the next ERA5 source block in a background process")

    infer = parser.add_argument_group("Infer · Device settings")
    infer.add_argument("--mesh-shape", type=str, default="1", help="Device mesh shape for distributed E2E inference (e.g. '4' or '2,2')")
    infer.add_argument("--mesh-axes", type=str, default=None, help="Comma-separated mesh axis names (auto-derived if omitted)")
    infer.add_argument("--odd-grid-strategy", type=str, choices=["crop", "pad", "none"], default="crop", help="How distributed odd grids should be handled when the mesh requires divisible spatial sizes")

    post = parser.add_argument_group("Post · Post-processing")
    post.add_argument("--post-workers", type=int, default=4, help="Post-processing thread pool workers (0 disables async)")
    post.add_argument("--post-queue-size", type=int, default=8, help="Maximum unfinished post-processing tasks, including running tasks")

    monitor = parser.add_argument_group("Monitor")
    monitor.add_argument("--eval", dest="eval_mode", action="store_true", help="Enable runtime timing and congestion monitor")

    debug = parser.add_argument_group("Debug")
    debug.add_argument("--no-prefetch", action="store_true", help="Disable the hourly step prefetch thread")
    debug.add_argument("--no-async", action="store_true", help="Run post-processing on the main thread")
    args = parser.parse_args()
    if args.era5_read_block_size < 1:
        parser.error("--era5-read-block-size must be positive")
    return args


def _resolve_requested_pre_cache_dir(args) -> str | None:
    if args.pre_cache_path:
        pre_cache_path = os.path.abspath(args.pre_cache_path)
        if args.build_pre_cache or os.path.exists(os.path.join(pre_cache_path, "manifest.json")):
            return pre_cache_path
        return find_e2e_pre_cache_dir(
            spectrum_dir=args.spectrum_dir,
            wave_nc=args.wave_nc,
            wind_nc=args.wind_nc,
            start_date=args.start_date,
            end_date=args.end_date,
            pre_cache_root=pre_cache_path,
            rescale_forcings=False,
            norm_stats_path=None,
            require_start_coverage=not bool(args.checkpoint_ini_state),
        )
    if args.build_pre_cache:
        return resolve_e2e_pre_cache_dir(
            spectrum_dir=args.spectrum_dir,
            wave_nc=args.wave_nc,
            wind_nc=args.wind_nc,
            start_date=args.start_date,
            end_date=args.end_date,
        )
    return None


def _maybe_build_pre_cache(args) -> str | None:
    cache_dir = _resolve_requested_pre_cache_dir(args)
    if not args.build_pre_cache:
        return cache_dir

    if args.pre_cache_path:
        pre_cache_path = os.path.abspath(args.pre_cache_path)
        pre_cache_root = os.path.dirname(pre_cache_path)
        pre_cache_name = os.path.basename(pre_cache_path)
    else:
        pre_cache_root = None
        pre_cache_name = None
    builder = E2EPrecacheBuilder(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        start_date=args.start_date,
        end_date=args.end_date,
        pre_cache_root=pre_cache_root,
        pre_cache_name=pre_cache_name,
        force=args.force_rebuild_pre_cache,
        rescale_forcings=False,
        norm_stats_path=None,
    )
    built_dir = builder.build()
    logger.info("Built E2E pre-cache at %s", built_dir)
    return built_dir


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()
    _setup_directories(args.results_dir)

    pre_cache_dir = _maybe_build_pre_cache(args)
    if pre_cache_dir is not None:
        provider = CachedStepWiseDataProvider(
            pre_cache_dir,
            spectrum_root_dir=args.spectrum_dir,
            wave_nc_path=args.wave_nc,
            wind_nc_path=args.wind_nc,
            rescale_forcings=False,
            norm_stats_path=None,
        )
        logger.info("Using E2E pre-cache: %s", pre_cache_dir)
    else:
        provider = StepWiseDataProvider(
            spectrum_root_dir=args.spectrum_dir,
            wave_nc_path=args.wave_nc,
            wind_nc_path=args.wind_nc,
            rescale_forcings=False,
            norm_stats_path=None,
            spectrum_read_workers=args.spectrum_read_workers,
            era5_read_block_size=args.era5_read_block_size,
            era5_prefetch=args.era5_prefetch,
            era5_prefetch_end=args.end_date,
        )
        if args.era5_prefetch and args.era5_read_block_size > 1:
            logger.info("ERA5 window prefetch enabled (block size=%d)", args.era5_read_block_size)
        if args.spectrum_read_workers:
            logger.info("Chunked spectrum reader enabled (processes=%d)", args.spectrum_read_workers)
    prefetcher: StepDataPrefetcher | None = None
    postprocessor: AsyncPostProcessor | None = None
    pbar = None
    postprocessing_drained = False
    try:
        ds_info = {
            "lon": np.asarray(provider.spec_lon, dtype=np.float32),
            "lat": np.asarray(provider.spec_lat, dtype=np.float32),
            "theta": _default_theta_deg(),
            "freq": _default_freq(),
        }
        model = create_inference_model(
            config_file=args.config_file,
            checkpoint_dir=args.checkpoint_dir,
            lon=ds_info["lon"],
            lat=ds_info["lat"],
            theta_deg=ds_info["theta"],
            freq=ds_info["freq"],
        )
        logger.info(describe_jax_runtime(model))
        input_norm = _load_input_norm(args.input_norm_path)
        resolved_output = _resolve_output_params(_parse_output_params(args.output_params))
        include_stokes = resolved_output is None or "stokes_u" in resolved_output or "stokes_v" in resolved_output

        # ---- Distributed setup ----
        is_distributed = args.mesh_shape.strip() != "1"
        step_sh = {}  # step-level shardings (empty → single-device)
        spatial_plan = None
        spatial_transform_fn = None  # used by prefetcher
        if is_distributed:
            from utils.distributed import (
                build_step_shardings,
                replicate_model,
                resolve_odd_grid_strategy,
                setup_distributed,
                spatial_plan_kind,
                transform_model_spatial_metadata,
                transform_spatial_array,
                transform_spatial_coordinates,
            )
            mesh, _shardings = setup_distributed(args.mesh_shape, args.mesh_axes)
            spatial_plan = resolve_odd_grid_strategy(
                (len(ds_info["lon"]), len(ds_info["lat"])),
                mesh,
                args.odd_grid_strategy,
            )
            if spatial_plan is not None:
                ds_info["lon"], ds_info["lat"] = transform_spatial_coordinates(
                    ds_info["lon"],
                    ds_info["lat"],
                    spatial_plan,
                )
                transform_model_spatial_metadata(model, spatial_plan)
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

                # Capture spatial_plan for prefetcher transform closure
                _sp = spatial_plan

                def spatial_transform_fn(step_data: dict) -> dict:
                    step_data["forcings"] = transform_spatial_array(step_data["forcings"], _sp, (2, 3))
                    step_data["bathy"] = transform_spatial_array(step_data["bathy"], _sp, (2, 3))
                    step_data["spec_label"] = transform_spatial_array(step_data["spec_label"], _sp, (2, 3))
                    step_data["mask"] = transform_spatial_array(step_data["mask"], _sp, (2, 3))
                    return step_data

            step_sh = build_step_shardings(mesh)
            replicate_model(model, mesh)

        # Sharding helpers (None → single-device path via align_to_model_device)
        spec_sharding = step_sh.get("spectra")
        forcing_sharding = step_sh.get("forcing")
        bathy_sharding = step_sh.get("bathy")
        mask_sharding = step_sh.get("mask")

        if args.checkpoint_ini_state:
            spec_next, effective_start = _load_checkpoint_spectrum(args.checkpoint_ini_state)
            if spatial_plan is not None:
                spec_next = transform_spatial_array(spec_next, spatial_plan, (1, 2))
        else:
            effective_start = pd.Timestamp(args.start_date)
            initial_spectrum = provider.load_initial_spectrum(effective_start)
            if spatial_plan is not None:
                initial_spectrum = transform_spatial_array(initial_spectrum, spatial_plan, (1, 2))
            spec_next = place_step_data(initial_spectrum, model, sharding=spec_sharding)

        input_norm = place_step_data(input_norm, model, sharding=None)  # always replicated

        target_times = pd.date_range(start=effective_start, end=args.end_date, freq="h")[1:]
        provider_validate_range = getattr(provider, "validate_time_range", None)
        if callable(provider_validate_range):
            if len(target_times) > 0:
                coverage_start = target_times[0] if args.checkpoint_ini_state else effective_start
                provider_validate_range(coverage_start, pd.Timestamp(args.end_date))
            elif not args.checkpoint_ini_state:
                provider_validate_range(effective_start, pd.Timestamp(args.end_date))
        checkpoint_times = set()
        if args.checkpoint_time:
            checkpoint_times = {pd.Timestamp(item.strip()) for item in args.checkpoint_time.split(",") if item.strip()}

        # ---- Pre-compute Stokes weights (one-time Newton iteration) ----
        stokes_cache: StokesCache | None = None
        if include_stokes:
            init_bathy_2d = np.asarray(provider.load_step_data(target_times[0])["bathy"][0, 0, :, :], dtype=np.float32)
            stokes_cache = precompute_stokes_weights(ds_info["freq"], ds_info["theta"], init_bathy_2d)
            logger.info("Stokes drift weights cached (Newton iteration done once)")

        # ---- Instantiate threading pipeline components ----
        enable_prefetch = not args.no_prefetch
        enable_async = not args.no_async and args.post_workers > 0

        if enable_prefetch:
            prefetcher = StepDataPrefetcher(
                provider, target_times,
                spatial_transform_fn=spatial_transform_fn,
                maxsize=max(1, args.pre_queue_size),
                max_workers=max(1, args.pre_workers),
            )
            prefetcher.start()
            logger.info(
                "Input prefetch started (workers=%d, queue size=%d)",
                max(1, args.pre_workers),
                max(1, args.pre_queue_size),
            )

        if enable_async:
            postprocessor = AsyncPostProcessor(
                max_workers=args.post_workers,
                max_outstanding=args.post_queue_size,
            )
            logger.info(
                "Async post-processing started (workers=%d, queue size=%d)",
                args.post_workers, args.post_queue_size,
            )
        elif not args.no_async and args.post_workers <= 0:
            logger.info("Async post-processing disabled because post_workers=%d", args.post_workers)

        eval_monitor: EvalMonitor | None = None
        if args.eval_mode:
            eval_monitor = EvalMonitor()
            logger.info("Eval monitor enabled")

        # ---- Main inference loop ----
        total_steps = len(target_times)
        metrics_history: list[dict] = []
        latest_metrics = None
        transfer_stats = {"host_transfer_count": 0, "host_transfer_bytes": 0}
        pbar = tqdm(target_times, desc="JAX E2E Inference", unit="step")

        for step_idx, current_time in enumerate(pbar):
            do_time = eval_monitor is not None and step_idx > 1  # skip first 2 steps to avoid startup noise
            if do_time:
                eval_monitor.start_step()

            # --- A. Data loading (prefetched or synchronous) ---
            if prefetcher is not None:
                step_data = prefetcher.get()
            else:
                step_data = provider.load_step_data(current_time)
                if spatial_plan is not None and spatial_transform_fn is not None:
                    step_data = spatial_transform_fn(step_data)

            forcing_input = step_data["forcings"][:, 0]
            bathy_input = step_data["bathy"][:, 0]
            target_input = step_data["spec_label"][:, 0]
            mask_input = step_data["mask"]

            if do_time:
                eval_monitor.end_stage("pre")

            # --- B. H2D transfer ---
            forcing_step = place_step_data(forcing_input, model, sharding=forcing_sharding)
            bathy_step = place_step_data(bathy_input, model, sharding=bathy_sharding)
            target_step = place_step_data(target_input, model, sharding=spec_sharding)
            mask = place_step_data(mask_input, model, sharding=mask_sharding)
            if do_time:
                eval_monitor.end_stage("h2d")

            spec_next = infer_single_step_compiled(
                model,
                spec_next,
                forcing_step,
                bathy_step,
                target_step,
                mask,
                input_norm=input_norm,
            )

            if do_time:
                eval_monitor.end_stage("model infer")

            # Wave parameters on device. Keep prediction, label, and NaN scan in one XLA graph
            # so the per-step path pays one dispatch and gives XLA room to fuse reductions.
            pred_params, label_params, has_nan_device = compute_wave_parameters_pair_and_nan_jax(
                spec_next,
                target_step,
                ds_info["freq"],
                ds_info["theta"],
                theta_in_degrees=True,
            )

            if do_time:
                eval_monitor.end_stage("param compute")

            # --- C. Device → Host transfer (synchronisation point) ---
            pred_params_host = device_to_host(pred_params, transfer_stats)
            label_params_host = device_to_host(label_params, transfer_stats)
            has_nan = bool(device_to_host(has_nan_device, transfer_stats))

            # spec_next host copy: only if checkpoint or Stokes needed
            save_checkpoint = current_time in checkpoint_times
            need_spec_host = save_checkpoint or (stokes_cache is not None)
            spec_pred_np = np.asarray(device_to_host(spec_next, transfer_stats)) if need_spec_host else None

            mask_host = np.squeeze(np.asarray(mask_input), axis=(0, 1, -1))

            if do_time:
                eval_monitor.end_stage("d2h")

            # --- D. Post-processing (async or synchronous) ---
            postproc_kwargs = dict(
                pred_params_host=pred_params_host,
                label_params_host=label_params_host,
                spec_pred_np=spec_pred_np,
                mask_host=mask_host,
                current_time=current_time,
                step_idx=step_idx,
                total_steps=total_steps,
                has_nan=has_nan,
                ds_info=ds_info,
                results_dir=args.results_dir,
                resolved_output=resolved_output,
                iwp_save_interval=args.iwp_save_interval,
                save_iwp_label=args.save_iwp_label,
                save_as=args.save_as,
                save_checkpoint=save_checkpoint,
                stokes_cache=stokes_cache,
            )

            if postprocessor is not None:
                postproc_kwargs = _copy_host_tree(postproc_kwargs)
                postprocessor.submit(_postprocess_one_step, **postproc_kwargs)
                completed = postprocessor.try_collect()
                if completed:
                    metrics_history.extend(completed)
                    latest_metrics = completed[-1]
            else:
                result = _postprocess_one_step(**postproc_kwargs)
                metrics_history.append(result)
                latest_metrics = result

            postfix = []
            if latest_metrics is not None:
                postfix.append(
                    f"RMSE: SWH {latest_metrics['swh_rmse_m']:.3f}m · "
                    f"MWD {latest_metrics['mwd_rmse_deg']:.2f}° · MWP {latest_metrics['mwp_rmse_s']:.3f}s"
                )
            if eval_monitor is not None:
                avgs = eval_monitor.get_averages()
                snapshot = postprocessor.get_snapshot() if postprocessor is not None else None
                if avgs:
                    post_time = f"{avgs['post']:.3f}s" if "post" in avgs else "—"
                    postfix.append(
                        f"Pre {avgs['pre']:.3f}s · "
                        f"H2D {avgs['h2d']:.3f}s · Model {avgs['model infer']:.3f}s · "
                        f"Param {avgs['param compute']:.3f}s · D2H {avgs['d2h']:.3f}s · Post {post_time}"
                    )
                    if snapshot is not None:
                        postfix.append(f"q {snapshot['outstanding']}/{snapshot['max_outstanding']}")
                if snapshot is not None and step_idx > 0 and step_idx % 500 == 0:
                    logger.info(
                        "[EVAL] step=%d/%d avg(s): pre=%.3f h2d=%.3f model infer=%.3f param compute=%.3f d2h=%.3f post=%.3f | "
                        "post queue=%d/%d running=%d/%d",
                        step_idx, total_steps,
                        avgs.get("pre", 0), avgs.get("h2d", 0), avgs.get("model infer", 0), avgs.get("param compute", 0), avgs.get("d2h", 0), avgs.get("post", 0),
                        snapshot["outstanding"], snapshot["max_outstanding"],
                        snapshot["running"], args.post_workers,
                    )
            if postfix:
                pbar.set_postfix_str(" | ".join(postfix))

            if do_time:
                eval_monitor.end_stage("post")

        if postprocessor is not None:
            logger.info("Draining post-processing queue...")
            postprocessor.drain()
            remaining = postprocessor.try_collect()
            if remaining:
                metrics_history.extend(remaining)
            postprocessing_drained = True

        if eval_monitor is not None:
            avgs = eval_monitor.get_averages()
            logger.info("[EVAL] Final stage mean per-step time (s):")
            logger.info("  %-12s: %.3f", "total", sum(avgs.values()))
            for stage, avg in avgs.items():
                logger.info("  %-12s: %.4f", stage, avg)

        # Ensure all metrics are collected (sort by step in case of async reordering)
        metrics_history.sort(key=lambda m: m["step"])

        metrics_summary = {
            "steps": len(metrics_history),
            "swh_rmse_m": float(np.nanmean([item["swh_rmse_m"] for item in metrics_history])) if metrics_history else float("nan"),
            "mwd_rmse_deg": float(np.nanmean([item["mwd_rmse_deg"] for item in metrics_history])) if metrics_history else float("nan"),
            "mwp_rmse_s": float(np.nanmean([item["mwp_rmse_s"] for item in metrics_history])) if metrics_history else float("nan"),
            "host_transfer_count": transfer_stats["host_transfer_count"],
            "host_transfer_bytes": transfer_stats["host_transfer_bytes"],
            "nan_steps": int(sum(1 for item in metrics_history if item["has_nan"])),
        }
        metrics_path = Path(args.results_dir) / "metrics" / "summary.json"
        history_path = Path(args.results_dir) / "metrics" / "history.json"
        with metrics_path.open("w", encoding="utf-8") as file:
            json.dump(metrics_summary, file, indent=2)
        with history_path.open("w", encoding="utf-8") as file:
            json.dump(metrics_history, file, indent=2)
        logger.info(f"Saved E2E metrics summary to {metrics_path}")
        logger.info(f"Saved E2E metrics history to {history_path}")
    finally:
        if pbar is not None:
            pbar.close()
        if prefetcher is not None:
            prefetcher.close()
        if postprocessor is not None:
            if not postprocessing_drained:
                try:
                    postprocessor.drain()
                except Exception:
                    logger.exception("Failed to drain post-processing queue during cleanup")
            postprocessor.shutdown()
        provider_close = getattr(provider, "close", None)
        if callable(provider_close):
            provider_close()


if __name__ == "__main__":
    main()
