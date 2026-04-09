from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataloader_source import create_infer_dataloader as create_infer_dataloader_torch
from dataloader_source import create_train_val_dataloaders_from_source as create_train_val_dataloaders_from_source_torch
from dataloader_source_jax import ThreadPrefetcher
from dataloader_source_jax import create_infer_dataloader as create_infer_dataloader_jax
from dataloader_source_jax import create_train_val_dataloaders_from_source as create_train_val_dataloaders_from_source_jax
from dataset_source import StepWiseDataProvider as TorchStepWiseDataProvider
from dataset_source_jax import StepWiseDataProvider as JaxStepWiseDataProvider
from inference import align_to_model_device, compute_stokes_drift_vector_jax, compute_wave_parameters_jax, create_inference_model, device_to_host, infer_single_step_compiled, run_batch_inference
from neuralwave_jax.architecture import create_jax_model_from_gin
from training.jax_bridge import stage_batch
from training.jax_training import compute_loss


DEMO_SPECTRUM_DIR = PROJECT_ROOT / "examples" / "data" / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = PROJECT_ROOT / "examples" / "data" / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = PROJECT_ROOT / "examples" / "data" / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"
JAX_CONFIG_NAME = "model_mlpParam_c5_sdnEmb2_NNTend"
TORCH_CONFIG_FILE = str(PROJECT_ROOT / "model_configs" / "model_mlp.gin")
DEMO_TRAIN_START = "2022-01-01 00:00:00"
DEMO_TRAIN_END = "2022-01-02 23:00:00"
DEMO_INFER_START = "2022-01-02 00:00:00"
DEMO_INFER_END = "2022-01-03 23:00:00"
DEMO_E2E_END = "2022-01-02 12:00:00"
DEMO_LEAD_TIME = 3
DEMO_BATCH_SIZE = 1
DEFAULT_OUTPUT = PROJECT_ROOT / "examples" / "outputs" / "g4_5d_benchmark" / "report.json"
DEFAULT_JAX_CHECKPOINT = PROJECT_ROOT / "examples" / "outputs" / "demo_train_jax_validation" / "best_checkpoint"


def _default_theta_deg() -> np.ndarray:
    return np.arange(7.5, 352.5 + 15, 15, dtype=np.float32)


def _default_freq() -> np.ndarray:
    return (np.full(30, 0.03453, dtype=np.float32) * (1.1 ** np.arange(0, 30))).astype(np.float32)


def _batch_numeric_nbytes(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, dict):
        return sum(_batch_numeric_nbytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_batch_numeric_nbytes(item) for item in value)
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            return 0
        return int(value.nbytes)
    if isinstance(value, np.generic):
        return int(np.asarray(value).nbytes)
    if isinstance(value, jax.Array):
        return int(value.size) * np.dtype(value.dtype).itemsize
    if hasattr(value, "element_size") and hasattr(value, "numel"):
        return int(value.element_size() * value.numel())
    return 0


def _close_loader_sources(*loaders) -> None:
    for loader in loaders:
        if loader is None or not hasattr(loader, "dataset"):
            continue
        dataset = loader.dataset
        close = getattr(dataset, "close", None)
        if callable(close):
            close()
            continue
        if getattr(dataset, "ds_wave", None) is not None:
            dataset.ds_wave.close()
        if getattr(dataset, "ds_wind", None) is not None:
            dataset.ds_wind.close()


def _close_provider(provider) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()
        return
    if getattr(provider, "ds_wave", None) is not None:
        provider.ds_wave.close()
    if getattr(provider, "ds_wind", None) is not None:
        provider.ds_wind.close()


def _iter_n_batches(loader, count: int):
    produced = 0
    while produced < count:
        for batch in loader:
            yield batch
            produced += 1
            if produced >= count:
                return


def _measure_pipeline(loader_factory, stage_fn, *, measured_batches: int, warmup_batches: int = 3) -> dict[str, float]:
    warm_loader = loader_factory()
    try:
        for batch in islice(_iter_n_batches(warm_loader, warmup_batches), warmup_batches):
            stage_fn(batch)
    finally:
        _close_loader_sources(warm_loader)

    loader = loader_factory()
    try:
        batch_sizes = []
        stage_times = []
        numeric_bytes = None
        start = time.perf_counter()
        for batch in _iter_n_batches(loader, measured_batches):
            batch_start = time.perf_counter()
            staged = stage_fn(batch)
            if isinstance(staged, tuple) and staged:
                batch_sizes.append(int(np.asarray(staged[0]).shape[0]))
            else:
                batch_sizes.append(1)
            if numeric_bytes is None:
                numeric_bytes = _batch_numeric_nbytes(staged)
            stage_times.append(time.perf_counter() - batch_start)
        elapsed = time.perf_counter() - start
    finally:
        _close_loader_sources(loader)

    total_batches = max(len(stage_times), 1)
    total_samples = max(sum(batch_sizes), 1)
    one_copy_bytes = float(numeric_bytes or 0)
    return {
        "measured_batches": total_batches,
        "measured_samples": total_samples,
        "single_batch_stage_ms": stage_times[0] * 1000.0,
        "avg_batch_stage_ms": float(np.mean(stage_times)) * 1000.0,
        "throughput_batches_per_sec": total_batches / elapsed,
        "throughput_samples_per_sec": total_samples / elapsed,
        "one_copy_bytes": one_copy_bytes,
    }


def benchmark_data_pipeline(*, measured_batches: int = 50) -> dict[str, Any]:
    old_loader_kwargs = dict(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=DEMO_TRAIN_START,
        end_date=DEMO_TRAIN_END,
        lead_time=DEMO_LEAD_TIME,
        batch_size=DEMO_BATCH_SIZE,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )

    def old_loader_factory():
        train_loader, _ = create_train_val_dataloaders_from_source_torch(**old_loader_kwargs)
        return train_loader

    def new_loader_factory():
        train_loader, _ = create_train_val_dataloaders_from_source_jax(**old_loader_kwargs)
        return train_loader

    def new_prefetch_loader_factory():
        return ThreadPrefetcher(new_loader_factory(), buffer_size=2)

    old_metrics = _measure_pipeline(old_loader_factory, lambda batch: stage_batch(batch[:6]), measured_batches=measured_batches)
    new_metrics = _measure_pipeline(new_loader_factory, lambda batch: stage_batch(batch[:6], allow_torch=False), measured_batches=measured_batches)
    new_prefetch_metrics = _measure_pipeline(new_prefetch_loader_factory, lambda batch: stage_batch(batch[:6], allow_torch=False), measured_batches=measured_batches)

    old_metrics["estimated_resident_bytes"] = old_metrics["one_copy_bytes"] * 3.0
    new_metrics["estimated_resident_bytes"] = new_metrics["one_copy_bytes"] * 2.0
    new_prefetch_metrics["estimated_resident_bytes"] = new_prefetch_metrics["one_copy_bytes"] * 2.0

    return {
        "old_loader_plus_bridge": old_metrics,
        "new_numpy_loader": new_metrics,
        "new_prefetch_loader": new_prefetch_metrics,
        "improvement_vs_old": {
            "numpy_single_batch_stage_ms_delta": new_metrics["single_batch_stage_ms"] - old_metrics["single_batch_stage_ms"],
            "numpy_throughput_ratio": new_metrics["throughput_batches_per_sec"] / old_metrics["throughput_batches_per_sec"],
            "prefetch_throughput_ratio": new_prefetch_metrics["throughput_batches_per_sec"] / old_metrics["throughput_batches_per_sec"],
            "resident_bytes_reduction_ratio": new_metrics["estimated_resident_bytes"] / old_metrics["estimated_resident_bytes"],
        },
    }


def compare_full_validation_loss_old_vs_new(*, config_name: str = JAX_CONFIG_NAME, config_dir: str | None = None) -> dict[str, Any]:
    old_train_loader, old_val_loader = create_train_val_dataloaders_from_source_torch(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=DEMO_TRAIN_START,
        end_date=DEMO_TRAIN_END,
        lead_time=DEMO_LEAD_TIME,
        batch_size=DEMO_BATCH_SIZE,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )
    new_train_loader, new_val_loader = create_train_val_dataloaders_from_source_jax(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        start_date=DEMO_TRAIN_START,
        end_date=DEMO_TRAIN_END,
        lead_time=DEMO_LEAD_TIME,
        batch_size=DEMO_BATCH_SIZE,
        train_split_ratio=0.8,
        num_workers=0,
        seed=42,
    )
    try:
        model = create_jax_model_from_gin(config_name, config_dir)
        model.set_wave_environment(
            lon=np.asarray(new_val_loader.dataset.spec_lon, dtype=np.float32),
            lat=np.asarray(new_val_loader.dataset.spec_lat, dtype=np.float32),
            theta=((180.0 - _default_theta_deg()) % 360.0) * np.pi / 180.0,
            freq=_default_freq(),
        )

        old_losses = []
        new_losses = []
        for old_batch, new_batch in zip(old_val_loader, new_val_loader):
            old_losses.append(float(compute_loss(model, stage_batch(old_batch[:6]))[0]))
            new_losses.append(float(compute_loss(model, stage_batch(new_batch[:6], allow_torch=False))[0]))
        old_arr = np.asarray(old_losses, dtype=np.float64)
        new_arr = np.asarray(new_losses, dtype=np.float64)
        return {
            "num_batches": int(len(old_arr)),
            "old_mean_loss": float(old_arr.mean()),
            "new_mean_loss": float(new_arr.mean()),
            "max_abs_diff": float(np.max(np.abs(old_arr - new_arr))),
        }
    finally:
        _close_loader_sources(old_train_loader, old_val_loader, new_train_loader, new_val_loader)


def _source_summary_from_loader(loader, model, *, freq: np.ndarray, theta_deg: np.ndarray) -> dict[str, Any]:
    pred_swh = []
    pred_mwd = []
    pred_mwp = []
    label_swh = []
    label_mwd = []
    label_mwp = []
    masks = []
    transfer_stats = {"host_transfer_count": 0, "host_transfer_bytes": 0}
    for batch in loader:
        result = run_batch_inference(
            model,
            batch,
            freq=freq,
            theta_deg=theta_deg,
            include_stokes=False,
            export_predictions=False,
            export_labels=False,
            export_param_outputs=True,
            export_stability=True,
            transfer_stats=transfer_stats,
        )
        pred_swh.append(result["pred_params"]["swh"])
        pred_mwd.append(result["pred_params"]["mwd"])
        pred_mwp.append(result["pred_params"]["mwp"])
        label_swh.append(result["label_params"]["swh"])
        label_mwd.append(result["label_params"]["mwd"])
        label_mwp.append(result["label_params"]["mwp"])
        masks.append(np.squeeze(np.asarray(batch[4]), axis=(1, -1)))

    pred_swh_arr = np.concatenate(pred_swh, axis=0)
    pred_mwd_arr = np.concatenate(pred_mwd, axis=0)
    pred_mwp_arr = np.concatenate(pred_mwp, axis=0)
    label_swh_arr = np.concatenate(label_swh, axis=0)
    label_mwd_arr = np.concatenate(label_mwd, axis=0)
    label_mwp_arr = np.concatenate(label_mwp, axis=0)
    mask_arr = np.concatenate(masks, axis=0)
    mask_exp = np.broadcast_to(mask_arr[:, None, :, :], pred_swh_arr.shape)

    swh_rmse = float(np.sqrt(np.mean((pred_swh_arr[mask_exp] - label_swh_arr[mask_exp]) ** 2)))
    mwp_rmse = float(np.sqrt(np.mean((pred_mwp_arr[mask_exp] - label_mwp_arr[mask_exp]) ** 2)))
    pr = np.deg2rad(pred_mwd_arr)
    lr = np.deg2rad(label_mwd_arr)
    cos_d = np.clip(np.cos(pr) * np.cos(lr) + np.sin(pr) * np.sin(lr), -1.0, 1.0)
    delta_deg = np.rad2deg(np.arccos(cos_d))
    mwd_rmse = float(np.sqrt(np.mean((delta_deg[mask_exp]) ** 2)))
    return {
        "swh_rmse_m": swh_rmse,
        "mwd_rmse_deg": mwd_rmse,
        "mwp_rmse_s": mwp_rmse,
        "host_transfer_count": int(transfer_stats["host_transfer_count"]),
        "host_transfer_bytes": int(transfer_stats["host_transfer_bytes"]),
    }


def compare_full_source_inference_old_vs_new(*, checkpoint_dir: str | Path = DEFAULT_JAX_CHECKPOINT) -> dict[str, Any]:
    time_index = pd.date_range(start=DEMO_INFER_START, end=DEMO_INFER_END, freq="h")
    sample_indices = list(range(8))
    old_loader = create_infer_dataloader_torch(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        sample_indices=sample_indices,
        time_index=time_index,
        lead_time=DEMO_LEAD_TIME,
        batch_size=DEMO_BATCH_SIZE,
        num_workers=0,
    )
    new_loader = create_infer_dataloader_jax(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        sample_indices=sample_indices,
        time_index=time_index,
        lead_time=DEMO_LEAD_TIME,
        batch_size=DEMO_BATCH_SIZE,
        num_workers=0,
    )
    try:
        model = create_inference_model(
            config_name=JAX_CONFIG_NAME,
            config_dir=None,
            checkpoint_dir=checkpoint_dir,
            lon=np.asarray(new_loader.dataset.spec_lon, dtype=np.float32),
            lat=np.asarray(new_loader.dataset.spec_lat, dtype=np.float32),
            theta_deg=_default_theta_deg(),
            freq=_default_freq(),
        )
        old_summary = _source_summary_from_loader(old_loader, model, freq=_default_freq(), theta_deg=_default_theta_deg())
        new_summary = _source_summary_from_loader(new_loader, model, freq=_default_freq(), theta_deg=_default_theta_deg())
        return {"old": old_summary, "new": new_summary}
    finally:
        _close_loader_sources(old_loader, new_loader)


def _e2e_summary_from_provider(provider, model) -> dict[str, Any]:
    effective_start = pd.Timestamp(DEMO_INFER_START)
    spec_next = align_to_model_device(provider.load_initial_spectrum(effective_start), model)
    target_times = pd.date_range(start=effective_start, end=DEMO_E2E_END, freq="h")[1:]
    metrics = []
    transfer_stats = {"host_transfer_count": 0, "host_transfer_bytes": 0}
    for current_time in target_times:
        step_data = provider.load_step_data(current_time)
        forcing_step = align_to_model_device(step_data["forcings"], model)[:, 0]
        bathy_step = align_to_model_device(step_data["bathy"], model)[:, 0]
        target_step = align_to_model_device(step_data["spec_label"], model)[:, 0]
        mask = align_to_model_device(step_data["mask"], model)
        spec_next = infer_single_step_compiled(
            model,
            spec_next,
            forcing_step,
            bathy_step,
            target_step,
            mask,
            input_norm=None,
        )
        pred_params = compute_wave_parameters_jax(spec_next, _default_freq(), _default_theta_deg(), theta_in_degrees=True)
        label_params = compute_wave_parameters_jax(target_step, _default_freq(), _default_theta_deg(), theta_in_degrees=True)
        pred_params_host = device_to_host(pred_params, transfer_stats)
        label_params_host = device_to_host(label_params, transfer_stats)
        mask_host = np.squeeze(np.asarray(step_data["mask"]), axis=(0, 1, -1))
        valid = mask_host.astype(bool)
        swh_rmse = float(np.sqrt(np.mean((pred_params_host["swh"][0][valid] - label_params_host["swh"][0][valid]) ** 2)))
        mwp_rmse = float(np.sqrt(np.mean((pred_params_host["mwp"][0][valid] - label_params_host["mwp"][0][valid]) ** 2)))
        cos_d = np.clip(
            np.cos(np.deg2rad(pred_params_host["mwd"][0])) * np.cos(np.deg2rad(label_params_host["mwd"][0]))
            + np.sin(np.deg2rad(pred_params_host["mwd"][0])) * np.sin(np.deg2rad(label_params_host["mwd"][0])),
            -1.0,
            1.0,
        )
        delta_deg = np.rad2deg(np.arccos(cos_d))
        mwd_rmse = float(np.sqrt(np.mean((delta_deg[valid]) ** 2)))
        metrics.append((swh_rmse, mwd_rmse, mwp_rmse, bool(device_to_host(jax.numpy.any(jax.numpy.isnan(spec_next)), transfer_stats))))
    return {
        "steps": len(metrics),
        "swh_rmse_m": float(np.mean([item[0] for item in metrics])),
        "mwd_rmse_deg": float(np.mean([item[1] for item in metrics])),
        "mwp_rmse_s": float(np.mean([item[2] for item in metrics])),
        "host_transfer_count": int(transfer_stats["host_transfer_count"]),
        "host_transfer_bytes": int(transfer_stats["host_transfer_bytes"]),
        "nan_steps": int(sum(1 for item in metrics if item[3])),
    }


def compare_full_e2e_old_vs_new(*, checkpoint_dir: str | Path = DEFAULT_JAX_CHECKPOINT) -> dict[str, Any]:
    old_provider = TorchStepWiseDataProvider(
        spectrum_root_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc_path=str(DEMO_WAVE_NC),
        wind_nc_path=str(DEMO_WIND_NC),
        rescale_forcings=False,
        norm_stats_path=None,
    )
    new_provider = JaxStepWiseDataProvider(
        spectrum_root_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc_path=str(DEMO_WAVE_NC),
        wind_nc_path=str(DEMO_WIND_NC),
        rescale_forcings=False,
        norm_stats_path=None,
    )
    try:
        model = create_inference_model(
            config_name=JAX_CONFIG_NAME,
            config_dir=None,
            checkpoint_dir=checkpoint_dir,
            lon=np.asarray(new_provider.spec_lon, dtype=np.float32),
            lat=np.asarray(new_provider.spec_lat, dtype=np.float32),
            theta_deg=_default_theta_deg(),
            freq=_default_freq(),
        )
        old_summary = _e2e_summary_from_provider(old_provider, model)
        new_summary = _e2e_summary_from_provider(new_provider, model)
        return {"old": old_summary, "new": new_summary}
    finally:
        _close_provider(old_provider)
        _close_provider(new_provider)


def _run_command(command: list[str], *, cwd: Path) -> dict[str, Any]:
    env = os.environ.copy()
    start = time.perf_counter()
    completed = subprocess.run(command, cwd=str(cwd), check=True, capture_output=True, text=True)
    elapsed = time.perf_counter() - start
    return {
        "command": command,
        "wall_time_sec": elapsed,
        "stdout_tail": completed.stdout.splitlines()[-10:],
        "stderr_tail": completed.stderr.splitlines()[-10:],
    }


def benchmark_framework_demos(*, device: str = "cpu", output_root: Path | None = None) -> dict[str, Any]:
    python_exe = sys.executable
    output_root = output_root or (DEFAULT_OUTPUT.parent / "framework_demo_runs")
    if output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    torch_train_dir = output_root / "torch_train"
    jax_train_dir = output_root / "jax_train"
    torch_source_dir = output_root / "torch_source"
    jax_source_dir = output_root / "jax_source"
    torch_e2e_dir = output_root / "torch_e2e"
    jax_e2e_dir = output_root / "jax_e2e"

    report = {}
    report["torch_train"] = _run_command([
        python_exe,
        "train_from_source.py",
        "--spectrum-dir", str(DEMO_SPECTRUM_DIR),
        "--wave-nc", str(DEMO_WAVE_NC),
        "--wind-nc", str(DEMO_WIND_NC),
        "--start-date", DEMO_TRAIN_START,
        "--end-date", DEMO_TRAIN_END,
        "--config-file", TORCH_CONFIG_FILE,
        "--save-dir", str(torch_train_dir),
        "--device", device,
        "--lead-time", str(DEMO_LEAD_TIME),
        "--batch-size", str(DEMO_BATCH_SIZE),
        "--epochs", "1",
        "--learning-rate", "5e-4",
        "--patience", "2",
        "--train-split-ratio", "0.8",
        "--num-workers", "0",
        "--seed", "42",
        "--no-compile",
    ], cwd=PROJECT_ROOT)
    report["jax_train"] = _run_command([
        python_exe,
        "train_jax.py",
        "--data-mode", "source",
        "--spectrum-dir", str(DEMO_SPECTRUM_DIR),
        "--wave-nc", str(DEMO_WAVE_NC),
        "--wind-nc", str(DEMO_WIND_NC),
        "--start-date", DEMO_TRAIN_START,
        "--end-date", DEMO_TRAIN_END,
        "--config-name", JAX_CONFIG_NAME,
        "--save-dir", str(jax_train_dir),
        "--lead-time", str(DEMO_LEAD_TIME),
        "--batch-size", str(DEMO_BATCH_SIZE),
        "--epochs", "1",
        "--learning-rate", "5e-4",
        "--patience", "2",
        "--train-split-ratio", "0.8",
        "--num-workers", "0",
        "--seed", "42",
    ], cwd=PROJECT_ROOT)
    report["torch_source_infer"] = _run_command([
        python_exe,
        "inference_from_source.py",
        "--spectrum-dir", str(DEMO_SPECTRUM_DIR),
        "--wave-nc", str(DEMO_WAVE_NC),
        "--wind-nc", str(DEMO_WIND_NC),
        "--start-date", DEMO_INFER_START,
        "--end-date", DEMO_INFER_END,
        "--config-file", TORCH_CONFIG_FILE,
        "--model-path", str(torch_train_dir / "best_model.pth"),
        "--results-dir", str(torch_source_dir),
        "--device", device,
        "--batch-size", str(DEMO_BATCH_SIZE),
        "--lead-time", str(DEMO_LEAD_TIME),
        "--sample-indices", "0:8:1",
        "--viz-samples", "0:2:1",
        "--save-sample-nc",
    ], cwd=PROJECT_ROOT)
    report["jax_source_infer"] = _run_command([
        python_exe,
        "inference_jax_from_source.py",
        "--spectrum-dir", str(DEMO_SPECTRUM_DIR),
        "--wave-nc", str(DEMO_WAVE_NC),
        "--wind-nc", str(DEMO_WIND_NC),
        "--start-date", DEMO_INFER_START,
        "--end-date", DEMO_INFER_END,
        "--config-name", JAX_CONFIG_NAME,
        "--checkpoint-dir", str(jax_train_dir / "best_checkpoint"),
        "--results-dir", str(jax_source_dir),
        "--batch-size", str(DEMO_BATCH_SIZE),
        "--lead-time", str(DEMO_LEAD_TIME),
        "--sample-indices", "0:8:1",
        "--save-sample-nc",
        "--save-spectra-samples", "0:2:1",
    ], cwd=PROJECT_ROOT)
    report["torch_e2e_infer"] = _run_command([
        python_exe,
        "inference_E2E.py",
        "--spectrum-dir", str(DEMO_SPECTRUM_DIR),
        "--wave-nc", str(DEMO_WAVE_NC),
        "--wind-nc", str(DEMO_WIND_NC),
        "--start-date", DEMO_INFER_START,
        "--end-date", DEMO_E2E_END,
        "--config-file", TORCH_CONFIG_FILE,
        "--model-path", str(torch_train_dir / "best_model.pth"),
        "--results-dir", str(torch_e2e_dir),
        "--device", device,
        "--num-workers", "1",
        "--max-outstanding", "2",
        "--iwp-save-interval", "3",
        "--save-as", "npy",
        "--output-params", "swh,mwd,mwp",
    ], cwd=PROJECT_ROOT)
    report["jax_e2e_infer"] = _run_command([
        python_exe,
        "inference_E2E_jax.py",
        "--spectrum-dir", str(DEMO_SPECTRUM_DIR),
        "--wave-nc", str(DEMO_WAVE_NC),
        "--wind-nc", str(DEMO_WIND_NC),
        "--start-date", DEMO_INFER_START,
        "--end-date", DEMO_E2E_END,
        "--config-name", JAX_CONFIG_NAME,
        "--checkpoint-dir", str(jax_train_dir / "best_checkpoint"),
        "--results-dir", str(jax_e2e_dir),
        "--iwp-save-interval", "3",
        "--save-as", "npz",
        "--output-params", "swh,mwd,mwp",
    ], cwd=PROJECT_ROOT)

    report["framework_speed_ratios"] = {
        "train_jax_vs_torch": report["jax_train"]["wall_time_sec"] / report["torch_train"]["wall_time_sec"],
        "source_infer_jax_vs_torch": report["jax_source_infer"]["wall_time_sec"] / report["torch_source_infer"]["wall_time_sec"],
        "e2e_infer_jax_vs_torch": report["jax_e2e_infer"]["wall_time_sec"] / report["torch_e2e_infer"]["wall_time_sec"],
    }
    report["output_dirs"] = {
        "torch_train": str(torch_train_dir),
        "jax_train": str(jax_train_dir),
        "torch_source": str(torch_source_dir),
        "jax_source": str(jax_source_dir),
        "torch_e2e": str(torch_e2e_dir),
        "jax_e2e": str(jax_e2e_dir),
    }
    return report


def build_report(*, measured_batches: int = 50, checkpoint_dir: str | Path = DEFAULT_JAX_CHECKPOINT, run_framework_demos: bool = False, framework_device: str = "cpu") -> dict[str, Any]:
    report = {
        "created_at": pd.Timestamp.now().isoformat(),
        "environment": {
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(device) for device in jax.devices()],
            "python_executable": sys.executable,
            "torch_framework_device": framework_device,
        },
        "data_pipeline_benchmark": benchmark_data_pipeline(measured_batches=measured_batches),
        "data_pipeline_consistency": {
            "validation_loss": compare_full_validation_loss_old_vs_new(),
            "source_inference": compare_full_source_inference_old_vs_new(checkpoint_dir=checkpoint_dir),
            "e2e_inference": compare_full_e2e_old_vs_new(checkpoint_dir=checkpoint_dir),
        },
    }
    if run_framework_demos:
        report["framework_demo_benchmark"] = benchmark_framework_demos(device=framework_device)
    return report


def _parse_args():
    parser = argparse.ArgumentParser(description="Benchmark and validate Gate 4.5D")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--measured-batches", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_JAX_CHECKPOINT))
    parser.add_argument("--run-framework-demos", action="store_true")
    parser.add_argument("--framework-device", type=str, default="cpu")
    return parser.parse_args()


def main():
    args = _parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(
        measured_batches=args.measured_batches,
        checkpoint_dir=args.checkpoint_dir,
        run_framework_demos=args.run_framework_demos,
        framework_device=args.framework_device,
    )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(json.dumps({
        "output": str(output_path),
        "data_pipeline_throughput_ratio": report["data_pipeline_benchmark"]["improvement_vs_old"]["numpy_throughput_ratio"],
        "prefetch_throughput_ratio": report["data_pipeline_benchmark"]["improvement_vs_old"]["prefetch_throughput_ratio"],
    }, indent=2))


if __name__ == "__main__":
    main()
