# -*- coding: utf-8 -*-
"""CLI entrypoint for Gate 5 JAX streaming E2E inference."""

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

from dataset_source_jax import StepWiseDataProvider
from inference import align_to_model_device, compute_stokes_drift_vector_jax, compute_wave_parameters_jax, create_inference_model, device_to_host, infer_single_step_compiled, place_step_data
from utils.jax_runtime import describe_jax_runtime
from utils.logger import create_logger


logger = create_logger()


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
    dataset.to_netcdf(output_path)
    return output_path


def _load_checkpoint_spectrum(path: str) -> tuple[jnp.ndarray, pd.Timestamp]:
    dataset = xr.open_dataset(path)
    spec = dataset["spectrum"].values.astype(np.float32)
    timestamp = pd.Timestamp(dataset.attrs.get("timestamp", "")) if dataset.attrs.get("timestamp") else None
    dataset.close()
    if timestamp is None or str(timestamp) == "NaT":
        stem = Path(path).stem
        date_part, hour_part = stem.replace("DWS_", "").split("_")
        timestamp = pd.Timestamp(f"{date_part[:4]}-{date_part[4:6]}-{date_part[6:8]} {hour_part}:00:00")
    return jnp.asarray(spec[None, ...]), timestamp


def _save_iwp(dataset_dict: dict[str, np.ndarray], mask: np.ndarray, timestamp: pd.Timestamp, ds_info: dict[str, np.ndarray], results_dir: str, prefix: str, output_params: set[str] | None, save_as: str) -> Path:
    params_to_save = sorted(dataset_dict.keys()) if output_params is None else [item for item in sorted(output_params) if item in dataset_dict]
    if save_as == "npz":
        output_path = Path(results_dir) / "integral_parameters" / prefix / f"IWP_{timestamp.strftime('%Y%m%d_%H')}.npz"
        np.savez(output_path, **{key: dataset_dict[key] for key in params_to_save}, mask=mask)
        return output_path

    dataset = xr.Dataset(
        {**{key: (("lon", "lat"), dataset_dict[key]) for key in params_to_save}, "mask": (("lon", "lat"), mask.astype(np.uint8))},
        coords={"lon": ds_info["lon"], "lat": ds_info["lat"]},
    )
    output_path = Path(results_dir) / "integral_parameters" / prefix / f"IWP_{timestamp.strftime('%Y%m%d_%H')}.nc"
    dataset.to_netcdf(output_path)
    return output_path


def _setup_directories(results_dir: str) -> None:
    for subdir in (
        "checkpoint_spectra",
        os.path.join("integral_parameters", "prediction"),
        os.path.join("integral_parameters", "label"),
        "metrics",
    ):
        os.makedirs(os.path.join(results_dir, subdir), exist_ok=True)


def _parse_args():
    parser = argparse.ArgumentParser(description="NeuralWave JAX E2E inference")
    parser.add_argument("--config-name", type=str, default="model_mlpParam_c5_sdnEmb2_NNTend")
    parser.add_argument("--config-dir", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--spectrum-dir", type=str, required=True)
    parser.add_argument("--wave-nc", type=str, required=True)
    parser.add_argument("--wind-nc", type=str, required=True)
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--checkpoint-time", type=str, default=None)
    parser.add_argument("--checkpoint-ini-state", type=str, default=None)
    parser.add_argument("--iwp-save-interval", type=int, default=24)
    parser.add_argument("--save-iwp-label", action="store_true")
    parser.add_argument("--save-as", choices=["nc", "npz"], default="npz")
    parser.add_argument("--input-norm-path", type=str, default=None)
    parser.add_argument("--output-params", type=str, default="swh,mwd,mwp")
    parser.add_argument("--mesh-shape", type=str, default="1", help="Device mesh shape for distributed E2E inference (e.g. '4' or '2,2')")
    parser.add_argument("--mesh-axes", type=str, default=None, help="Comma-separated mesh axis names (auto-derived if omitted)")
    parser.add_argument("--odd-grid-strategy", type=str, choices=["crop", "pad", "none"], default="crop", help="How distributed odd grids should be handled when the mesh requires divisible spatial sizes")
    return parser.parse_args()


def main():
    args = _parse_args()
    _setup_directories(args.results_dir)

    provider = StepWiseDataProvider(
        spectrum_root_dir=args.spectrum_dir,
        wave_nc_path=args.wave_nc,
        wind_nc_path=args.wind_nc,
        rescale_forcings=False,
        norm_stats_path=None,
    )
    ds_info = {
        "lon": np.asarray(provider.spec_lon, dtype=np.float32),
        "lat": np.asarray(provider.spec_lat, dtype=np.float32),
        "theta": _default_theta_deg(),
        "freq": _default_freq(),
    }
    model = create_inference_model(
        config_name=args.config_name,
        config_dir=args.config_dir,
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

    target_times = pd.date_range(start=effective_start, end=args.end_date, freq="H")[1:]
    checkpoint_times = set()
    if args.checkpoint_time:
        checkpoint_times = {pd.Timestamp(item.strip()) for item in args.checkpoint_time.split(",") if item.strip()}

    metrics_history = []
    transfer_stats = {"host_transfer_count": 0, "host_transfer_bytes": 0}
    pbar = tqdm(target_times, desc="JAX E2E Inference", unit="step")
    for step_idx, current_time in enumerate(pbar):
        step_data = provider.load_step_data(current_time)
        forcing_input = step_data["forcings"][:, 0]
        bathy_input = step_data["bathy"][:, 0]
        target_input = step_data["spec_label"][:, 0]
        mask_input = step_data["mask"]
        if spatial_plan is not None:
            forcing_input = transform_spatial_array(forcing_input, spatial_plan, (1, 2))
            bathy_input = transform_spatial_array(bathy_input, spatial_plan, (1, 2))
            target_input = transform_spatial_array(target_input, spatial_plan, (1, 2))
            mask_input = transform_spatial_array(mask_input, spatial_plan, (2, 3))

        forcing_step = place_step_data(forcing_input, model, sharding=forcing_sharding)
        bathy_step = place_step_data(bathy_input, model, sharding=bathy_sharding)
        target_step = place_step_data(target_input, model, sharding=spec_sharding)
        mask = place_step_data(mask_input, model, sharding=mask_sharding)
        spec_next = infer_single_step_compiled(
            model,
            spec_next,
            forcing_step,
            bathy_step,
            target_step,
            mask,
            input_norm=input_norm,
        )

        pred_params = compute_wave_parameters_jax(spec_next, ds_info["freq"], ds_info["theta"], theta_in_degrees=True)
        label_params = compute_wave_parameters_jax(target_step, ds_info["freq"], ds_info["theta"], theta_in_degrees=True)
        if include_stokes:
            pred_params.update(compute_stokes_drift_vector_jax(spec_next, ds_info["freq"], ds_info["theta"], bathy_step, theta_in_degrees=True))
            label_params.update(compute_stokes_drift_vector_jax(target_step, ds_info["freq"], ds_info["theta"], bathy_step, theta_in_degrees=True))

        pred_params_host = device_to_host(pred_params, transfer_stats)
        label_params_host = device_to_host(label_params, transfer_stats)
        mask_host = np.squeeze(np.asarray(mask_input), axis=(0, 1, -1))
        swh_rmse = _rmse_masked(pred_params_host["swh"][0], label_params_host["swh"][0], mask_host)
        mwd_rmse = _circular_rmse_deg_masked(pred_params_host["mwd"][0], label_params_host["mwd"][0], mask_host)
        mwp_rmse = _rmse_masked(pred_params_host["mwp"][0], label_params_host["mwp"][0], mask_host)
        has_nan = bool(device_to_host(jnp.any(jnp.isnan(spec_next)), transfer_stats))
        pbar.set_postfix(swh_rmse=f"{swh_rmse:.3f}m", mwd_rmse=f"{mwd_rmse:.2f}°", mwp_rmse=f"{mwp_rmse:.3f}s")

        should_save_iwp = args.iwp_save_interval > 0 and (step_idx % args.iwp_save_interval == 0 or step_idx == len(target_times) - 1)
        if should_save_iwp:
            _save_iwp(
                {key: value[0] for key, value in pred_params_host.items()},
                mask_host,
                current_time,
                ds_info,
                args.results_dir,
                "prediction",
                resolved_output,
                args.save_as,
            )
            if args.save_iwp_label:
                _save_iwp(
                    {key: value[0] for key, value in label_params_host.items()},
                    mask_host,
                    current_time,
                    ds_info,
                    args.results_dir,
                    "label",
                    resolved_output,
                    args.save_as,
                )

        if current_time in checkpoint_times:
            spec_next_host = device_to_host(spec_next, transfer_stats)
            _save_checkpoint_spectrum(spec_next_host, current_time, ds_info, args.results_dir)

        metrics_history.append(
            {
                "time": str(current_time),
                "step": step_idx,
                "swh_rmse_m": swh_rmse,
                "mwd_rmse_deg": mwd_rmse,
                "mwp_rmse_s": mwp_rmse,
                "has_nan": has_nan,
            }
        )

    metrics_summary = {
        "steps": len(metrics_history),
        "swh_rmse_m": float(np.nanmean([item["swh_rmse_m"] for item in metrics_history])),
        "mwd_rmse_deg": float(np.nanmean([item["mwd_rmse_deg"] for item in metrics_history])),
        "mwp_rmse_s": float(np.nanmean([item["mwp_rmse_s"] for item in metrics_history])),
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


if __name__ == "__main__":
    main()