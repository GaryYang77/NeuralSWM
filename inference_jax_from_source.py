# -*- coding: utf-8 -*-
"""CLI entrypoint for Gate 5 JAX source-data inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from tqdm import tqdm

from dataloader_source_jax import create_infer_dataloader
from inference import create_inference_model, run_batch_inference
from neuralwave_jax.architecture import DEFAULT_CONFIG_FILE
from utils.jax_runtime import describe_jax_runtime
from utils.logger import create_logger


logger = create_logger()


def _default_theta_deg() -> np.ndarray:
    return np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)


def _default_freq() -> np.ndarray:
    return (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(0, 30))).astype(np.float32)


def _parse_indices(spec: str | None, total_samples: int) -> list[int]:
    if spec is None or spec.strip() in {"", "all", "*"}:
        return list(range(max(0, total_samples)))

    spec = spec.strip()
    if ":" in spec:
        parts = spec.split(":")
        if len(parts) not in {2, 3}:
            raise ValueError(f"Invalid range syntax: {spec}")
        start = int(parts[0]) if parts[0] else 0
        stop = int(parts[1]) if parts[1] else total_samples
        step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
        return list(range(start, min(stop, total_samples), step))

    return [int(item.strip()) for item in spec.split(",") if item.strip()]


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


def _rmse_masked(pred: np.ndarray, label: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool) & (~np.isnan(pred)) & (~np.isnan(label))
    if not np.any(valid):
        return float("nan")
    return float(np.sqrt(np.mean((pred[valid] - label[valid]) ** 2)))


def _altimetry_error_metrics(pred: np.ndarray, observed: np.ndarray, valid: np.ndarray) -> dict[str, float | int]:
    error = np.asarray(pred)[valid] - np.asarray(observed)[valid]
    if error.size == 0:
        return {"rmse_m": float("nan"), "mae_m": float("nan"), "bias_m": float("nan"), "count": 0}
    return {
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "mae_m": float(np.mean(np.abs(error))),
        "bias_m": float(np.mean(error)),
        "count": int(error.size),
    }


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


def _parse_output_params(output_params: str | None) -> set[str] | None:
    if output_params is None:
        return None
    parts = [item.strip().lower() for item in output_params.split(",") if item.strip()]
    return set(parts) if parts else None


def _normalize_batch_times(batch_times, batch_size: int) -> np.ndarray:
    times = np.asarray(batch_times)
    times = np.squeeze(times)
    if times.ndim == 0:
        return np.full((batch_size, 1), str(times))
    if times.ndim == 1:
        return np.tile(times.reshape(1, -1), (batch_size, 1))
    if times.ndim == 2:
        if times.shape[0] == batch_size:
            return times
        if times.shape[1] == batch_size:
            return times.T
    return times.reshape(batch_size, -1)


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


def _setup_directories(results_dir: str) -> None:
    for subdir in ("integral_parameters", "metrics", "sample_spectra"):
        os.makedirs(os.path.join(results_dir, subdir), exist_ok=True)


def _save_wave_parameters_dataset(records, ds_info: dict[str, np.ndarray], results_dir: str, output_params: set[str] | None) -> Path:
    params_to_save = ["swh", "mwd", "mwp", "stokes_u", "stokes_v"]
    if output_params is not None:
        params_to_save = [param for param in params_to_save if param in output_params]

    samples = [item for record in records for item in record["indices"]]
    actual_times = np.concatenate([record["actual_times"] for record in records], axis=0)
    masks = np.concatenate([record["mask"] for record in records], axis=0)
    stability = np.concatenate([record["stability"] for record in records], axis=0)
    coords = {
        "sample": samples,
        "time_step": range(actual_times.shape[1]),
        "lon": ds_info["lon"],
        "lat": ds_info["lat"],
    }
    data_vars = {
        "mask": (("sample", "lon", "lat"), masks.astype(np.uint8)),
        "actual_time": (("sample", "time_step"), actual_times),
        "stability": (("sample", "time_step"), stability.astype(np.uint8)),
    }

    for param in params_to_save:
        pred = np.concatenate([record["predictions"][param] for record in records], axis=0)
        label = np.concatenate([record["labels"][param] for record in records], axis=0)
        data_vars[f"{param}_pred"] = (("sample", "time_step", "lon", "lat"), pred)
        data_vars[f"{param}_true"] = (("sample", "time_step", "lon", "lat"), label)

    if records and "altimetry_swh" in records[0]:
        altimetry_swh = np.concatenate([record["altimetry_swh"] for record in records], axis=0)
        altimetry_mask = np.concatenate([record["altimetry_mask"] for record in records], axis=0)
        data_vars["swh_altimetry"] = (("sample", "time_step", "lon", "lat"), altimetry_swh)
        data_vars["altimetry_mask"] = (("sample", "time_step", "lon", "lat"), altimetry_mask.astype(np.uint8))

    dataset = xr.Dataset(data_vars, coords=coords)
    dataset.attrs["description"] = "Wave integral parameters from NeuralSWM JAX inference"
    dataset.attrs["created"] = pd.Timestamp.now().isoformat()
    output_path = Path(results_dir) / "integral_parameters" / "wave_parameters.nc"
    dataset.to_netcdf(output_path)
    return output_path


def _save_sample_spectra(result, batch, batch_indices: list[int], batch_times, ds_info: dict[str, np.ndarray], results_dir: str, requested_samples: set[int] | None) -> None:
    if not requested_samples:
        return

    predictions = np.asarray(result["predictions"])
    labels = np.asarray(result["labels"])
    forcings = np.asarray(batch[1])
    bathy = np.asarray(batch[2])
    mask = np.asarray(batch[4])
    actual_times = _normalize_batch_times(batch_times, len(batch_indices))
    for local_idx, sample_idx in enumerate(batch_indices):
        if sample_idx not in requested_samples:
            continue
        sample_dir = Path(results_dir) / "sample_spectra"
        sample_dir.mkdir(parents=True, exist_ok=True)
        ds = xr.Dataset(
            {
                "prediction": (("time_step", "lon", "lat", "direction", "frequency"), predictions[local_idx]),
                "label": (("time_step", "lon", "lat", "direction", "frequency"), labels[local_idx]),
                "forcings": (("time_step", "lon", "lat", "forcing"), forcings[local_idx]),
                "bathy": (("time_step", "lon", "lat"), np.squeeze(bathy[local_idx], axis=-1) if bathy.ndim == 5 else bathy[local_idx]),
                "mask": (("lon", "lat"), np.squeeze(mask[local_idx], axis=(0, -1))),
                "actual_time": (("time_step",), np.asarray(actual_times[local_idx]).reshape(-1)),
            },
            coords={
                "time_step": range(predictions.shape[1]),
                "lon": ds_info["lon"],
                "lat": ds_info["lat"],
                "direction": ds_info["theta"],
                "frequency": ds_info["freq"],
                "forcing": ["bathymetry", "wind_u", "wind_v"],
            },
        )
        ds.to_netcdf(sample_dir / f"sample_{sample_idx:06d}.nc")


def _parse_args():
    parser = argparse.ArgumentParser(description="NeuralWave JAX inference from source data")
    parser.add_argument("--config-file", type=str, default=str(DEFAULT_CONFIG_FILE), help="Path to JAX gin config file")
    parser.add_argument("--checkpoint-dir", type=str, required=True)
    parser.add_argument("--spectrum-dir", type=str, required=True)
    parser.add_argument("--wave-nc", type=str, required=True)
    parser.add_argument("--wind-nc", type=str, required=True)
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--lead-time", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-indices", type=str, default=None)
    parser.add_argument("--save-sample-nc", action="store_true")
    parser.add_argument("--save-spectra-samples", type=str, default=None)
    parser.add_argument("--rescale-forcings", action="store_true")
    parser.add_argument("--norm-stats-path", type=str, default=None)
    parser.add_argument("--input-norm-path", type=str, default=None)
    parser.add_argument("--output-params", type=str, default="swh,mwd,mwp")
    parser.add_argument("--lon", type=float, nargs=2, metavar=("MIN", "MAX"), default=None, help="Continuous longitude bounds")
    parser.add_argument("--lat", type=float, nargs=2, metavar=("A", "B"), default=None, help="Latitude bounds; either order is accepted")
    parser.add_argument("--altimetry-nc", type=str, default=None, help="Single altimetry NetCDF containing swh observations")
    parser.add_argument("--mesh-shape", type=str, default="1", help="Device mesh shape for distributed inference (e.g. '4' or '2,2')")
    parser.add_argument("--mesh-axes", type=str, default=None, help="Comma-separated mesh axis names (auto-derived if omitted)")
    parser.add_argument("--odd-grid-strategy", type=str, choices=["crop", "pad", "none"], default="crop", help="How distributed odd grids should be handled when the mesh requires divisible spatial sizes")
    return parser.parse_args()


def main():
    args = _parse_args()
    _setup_directories(args.results_dir)

    time_index = pd.date_range(start=args.start_date, end=args.end_date, freq="H")
    total_samples = len(time_index) - args.lead_time
    sample_indices = _parse_indices(args.sample_indices, total_samples)
    infer_loader = create_infer_dataloader(
        spectrum_dir=args.spectrum_dir,
        wave_nc=args.wave_nc,
        wind_nc=args.wind_nc,
        sample_indices=sample_indices,
        time_index=time_index,
        lead_time=args.lead_time,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        rescale_forcings=args.rescale_forcings,
        norm_stats_path=args.norm_stats_path,
        sparse_mask_path=None,
        lon=args.lon,
        lat=args.lat,
        altimetry_nc_path=args.altimetry_nc,
    )

    ds_obj = infer_loader.dataset
    ds_info = {
        "lon": np.asarray(ds_obj.spec_lon, dtype=np.float32),
        "lat": np.asarray(ds_obj.spec_lat, dtype=np.float32),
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
    save_spectra_samples = set(_parse_indices(args.save_spectra_samples, total_samples)) if args.save_spectra_samples else None

    # ---- Distributed setup ----
    is_distributed = args.mesh_shape.strip() != "1"
    batch_shardings = None
    spatial_plan = None
    if is_distributed:
        from utils.distributed import (
            apply_spatial_transform,
            replicate_model,
            resolve_odd_grid_strategy,
            setup_distributed,
            spatial_plan_kind,
            transform_model_spatial_metadata,
            transform_spatial_coordinates,
        )
        mesh, shardings = setup_distributed(args.mesh_shape, args.mesh_axes)
        batch_shardings = shardings["batch"]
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
        replicate_model(model, mesh)
    else:
        apply_spatial_transform = None

    records = []
    transfer_stats = {"host_transfer_count": 0, "host_transfer_bytes": 0}
    pbar = tqdm(range(0, len(sample_indices), args.batch_size), desc="JAX Inference Batches")
    for batch_idx, batch in zip(pbar, infer_loader):
        prepared_batch = batch if spatial_plan is None else apply_spatial_transform(batch, spatial_plan)
        batch_times = prepared_batch[6]
        result = run_batch_inference(
            model,
            prepared_batch,
            freq=ds_info["freq"],
            theta_deg=ds_info["theta"],
            input_norm=input_norm,
            include_stokes=include_stokes,
            export_predictions=bool(save_spectra_samples),
            export_labels=bool(save_spectra_samples),
            export_param_outputs=True,
            export_stability=True,
            transfer_stats=transfer_stats,
            batch_shardings=batch_shardings,
        )

        batch_start = batch_idx
        batch_end = min(batch_start + len(result["stability"]), len(sample_indices))
        batch_indices = sample_indices[batch_start:batch_end]
        mask_np = np.squeeze(np.asarray(prepared_batch[4]), axis=(1, -1))
        actual_times = _normalize_batch_times(batch_times, len(batch_indices))
        mask_exp = np.broadcast_to(mask_np[:, None, :, :], result["pred_params"]["swh"].shape)

        swh_rmse = _rmse_masked(result["pred_params"]["swh"], result["label_params"]["swh"], mask_exp)
        mwd_rmse = _circular_rmse_deg_masked(result["pred_params"]["mwd"], result["label_params"]["mwd"], mask_exp)
        mwp_rmse = _rmse_masked(result["pred_params"]["mwp"], result["label_params"]["mwp"], mask_exp)
        pbar.set_postfix(swh_rmse=f"{swh_rmse:.3f}m", mwd_rmse=f"{mwd_rmse:.2f}deg", mwp_rmse=f"{mwp_rmse:.3f}s")

        record = {
                "indices": batch_indices,
                "predictions": result["pred_params"],
                "labels": result["label_params"],
                "mask": mask_np,
                "actual_times": actual_times,
                "stability": result["stability"],
            }
        if len(prepared_batch) == 9:
            record["altimetry_swh"] = np.asarray(prepared_batch[7])
            record["altimetry_mask"] = np.asarray(prepared_batch[8], dtype=bool)
        records.append(record)
        if save_spectra_samples:
            _save_sample_spectra(result, prepared_batch, batch_indices, batch_times, ds_info, args.results_dir, save_spectra_samples)

    output_path = _save_wave_parameters_dataset(records, ds_info, args.results_dir, resolved_output)
    metrics = {
        "swh_rmse_m": _rmse_masked(
            np.concatenate([record["predictions"]["swh"] for record in records], axis=0),
            np.concatenate([record["labels"]["swh"] for record in records], axis=0),
            np.broadcast_to(
                np.concatenate([record["mask"] for record in records], axis=0)[:, None, :, :],
                np.concatenate([record["predictions"]["swh"] for record in records], axis=0).shape,
            ),
        ),
        "mwd_rmse_deg": _circular_rmse_deg_masked(
            np.concatenate([record["predictions"]["mwd"] for record in records], axis=0),
            np.concatenate([record["labels"]["mwd"] for record in records], axis=0),
            np.broadcast_to(
                np.concatenate([record["mask"] for record in records], axis=0)[:, None, :, :],
                np.concatenate([record["predictions"]["mwd"] for record in records], axis=0).shape,
            ),
        ),
        "mwp_rmse_s": _rmse_masked(
            np.concatenate([record["predictions"]["mwp"] for record in records], axis=0),
            np.concatenate([record["labels"]["mwp"] for record in records], axis=0),
            np.broadcast_to(
                np.concatenate([record["mask"] for record in records], axis=0)[:, None, :, :],
                np.concatenate([record["predictions"]["mwp"] for record in records], axis=0).shape,
            ),
        ),
        "host_transfer_count": transfer_stats["host_transfer_count"],
        "host_transfer_bytes": transfer_stats["host_transfer_bytes"],
        "wave_parameters_path": str(output_path),
    }
    if records and "altimetry_swh" in records[0]:
        predicted_swh = np.concatenate([record["predictions"]["swh"] for record in records], axis=0)
        spectrum_swh = np.concatenate([record["labels"]["swh"] for record in records], axis=0)
        observed_swh = np.concatenate([record["altimetry_swh"] for record in records], axis=0)
        observed_mask = np.concatenate([record["altimetry_mask"] for record in records], axis=0)
        common_valid = (
            observed_mask
            & np.isfinite(observed_swh)
            & np.isfinite(predicted_swh)
            & np.isfinite(spectrum_swh)
        )
        metrics["altimetry"] = {
            "prediction_vs_altimetry": _altimetry_error_metrics(predicted_swh, observed_swh, common_valid),
            "spectrum_label_vs_altimetry": _altimetry_error_metrics(spectrum_swh, observed_swh, common_valid),
        }
    metrics_path = Path(args.results_dir) / "metrics" / "summary.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    logger.info(f"Saved source inference outputs to {output_path}")
    logger.info(f"Saved source inference metrics to {metrics_path}")


if __name__ == "__main__":
    main()
