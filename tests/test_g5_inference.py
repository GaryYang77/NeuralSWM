# -*- coding: utf-8 -*-
"""Gate 5 inference consistency tests for NeuralWave JAX."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import jax
import numpy as np
import pytest
import torch
import xarray as xr
from flax import nnx

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from inference import compute_wave_parameters_jax, rollout_batch, run_batch_inference
from dataloader_source import create_infer_dataloader
from tests.test_g4_training import _make_synced_models, _wave_environment
from training.jax_bridge import stage_value
from utils.utils import calculate_wave_parameters


CONFIG_NAME = "model_mlpParam_c5_sdnEmb2_NNTend"
GRID_SHAPE = (4, 3)
SPEC_SHAPE = (24, 30)
TRANSFER_BUDGET_COUNT = 8
TRANSFER_BUDGET_BYTES = 200000
DEMO_SPECTRUM_DIR = Path(PROJECT_ROOT) / "examples" / "data" / "wave_spectrum_nc_2022_demo"
DEMO_WAVE_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wave_fujian_demo.nc"
DEMO_WIND_NC = Path(PROJECT_ROOT) / "examples" / "data" / "environ_forcings" / "ERA5_2022_wind_fujian_demo.nc"


def _theta_deg() -> np.ndarray:
    _, _, theta, _ = _wave_environment()
    return np.rad2deg(theta).astype(np.float32)


def _freq() -> np.ndarray:
    _, _, _, freq = _wave_environment()
    return freq.astype(np.float32)


def _demo_lon_lat() -> tuple[np.ndarray, np.ndarray]:
    _require_demo_files()
    sample_file = next(DEMO_SPECTRUM_DIR.rglob("*.nc"))
    with xr.open_dataset(sample_file, decode_timedelta=False) as ds:
        lon = ds["lon"].values.astype(np.float32)
        lat = ds["lat"].values.astype(np.float32)
    return lon, lat


def _set_demo_wave_environment(torch_model, jax_model) -> None:
    lon, lat = _demo_lon_lat()
    _, _, theta, freq = _wave_environment()
    torch_model.set_wave_environment(
        torch.from_numpy(lon),
        torch.from_numpy(lat),
        torch.from_numpy(theta.astype(np.float32)),
        torch.from_numpy(freq.astype(np.float32)),
    )
    jax_model.set_wave_environment(
        lon,
        lat,
        theta.astype(np.float32),
        freq.astype(np.float32),
    )


def _require_demo_files() -> None:
    required = [DEMO_SPECTRUM_DIR, DEMO_WAVE_NC, DEMO_WIND_NC]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        pytest.skip(f"demo data unavailable: {missing}")


def _load_real_demo_batch(lead_time: int = 48, sample_index: int = 0):
    _require_demo_files()
    time_index = np.array(np.arange(np.datetime64("2022-01-01T00:00:00"), np.datetime64("2022-01-03T23:00:00") + np.timedelta64(1, "h"), np.timedelta64(1, "h")), dtype="datetime64[h]")
    time_index = time_index.astype("datetime64[s]").astype(object)
    time_index = [np.datetime64(item).astype("datetime64[s]").astype(object) for item in time_index]
    import pandas as pd
    time_index = pd.to_datetime(time_index)
    total_samples = len(time_index) - lead_time
    if total_samples <= sample_index:
        pytest.skip(f"demo time range does not support lead_time={lead_time}")
    loader = create_infer_dataloader(
        spectrum_dir=str(DEMO_SPECTRUM_DIR),
        wave_nc=str(DEMO_WAVE_NC),
        wind_nc=str(DEMO_WIND_NC),
        sample_indices=[sample_index],
        time_index=time_index,
        lead_time=lead_time,
        batch_size=1,
        num_workers=0,
        rescale_forcings=False,
        norm_stats_path=None,
        sparse_mask_path=None,
    )
    batch = next(iter(loader))
    return tuple(batch[:6])


def _torch_rollout(model, batch):
    spec_ini, forcings, bathy, targets, mask, _sparse_mask = batch
    spec_ini_t = spec_ini.float() if isinstance(spec_ini, torch.Tensor) else torch.from_numpy(spec_ini).float()
    forcings_t = forcings.float() if isinstance(forcings, torch.Tensor) else torch.from_numpy(forcings).float()
    bathy_t = bathy.float() if isinstance(bathy, torch.Tensor) else torch.from_numpy(bathy).float()
    targets_t = targets.float() if isinstance(targets, torch.Tensor) else torch.from_numpy(targets).float()
    mask_t = mask.bool() if isinstance(mask, torch.Tensor) else torch.from_numpy(mask).bool()

    spectra_next = torch.nan_to_num(spec_ini_t).squeeze(1)
    rollout = []
    with torch.no_grad():
        for step in range(targets_t.shape[1]):
            environments = {
                "depth": bathy_t[:, step].squeeze(-1),
                "bathymetry": forcings_t[:, step, :, :, 0],
                "wind_u": forcings_t[:, step, :, :, 1],
                "wind_v": forcings_t[:, step, :, :, 2],
            }
            boundary_condition = targets_t[:, step].clone()
            boundary_condition[:, 1:-1, 1:-1, :, :] = 0.0
            step_mask = mask_t.squeeze(-1).squeeze(1).clone()
            step_mask[boundary_condition.sum(dim=(-2, -1)) > 0] = False
            spectra_next = model(spectra_next, environments, step_mask, boundary_condition)
            rollout.append(spectra_next.detach().cpu().numpy())
    return np.stack(rollout, axis=1)


def _torch_rollout_wave_parameters(model, batch, freq: np.ndarray, theta_deg: np.ndarray) -> dict[str, np.ndarray]:
    spec_ini, forcings, bathy, targets, mask, _sparse_mask = batch
    spec_ini_t = spec_ini.float() if isinstance(spec_ini, torch.Tensor) else torch.from_numpy(spec_ini).float()
    forcings_t = forcings.float() if isinstance(forcings, torch.Tensor) else torch.from_numpy(forcings).float()
    bathy_t = bathy.float() if isinstance(bathy, torch.Tensor) else torch.from_numpy(bathy).float()
    targets_t = targets.float() if isinstance(targets, torch.Tensor) else torch.from_numpy(targets).float()
    mask_t = mask.bool() if isinstance(mask, torch.Tensor) else torch.from_numpy(mask).bool()

    spectra_next = torch.nan_to_num(spec_ini_t).squeeze(1)
    swh_steps = []
    mwd_steps = []
    mwp_steps = []
    with torch.no_grad():
        for step in range(targets_t.shape[1]):
            environments = {
                "depth": bathy_t[:, step].squeeze(-1),
                "bathymetry": forcings_t[:, step, :, :, 0],
                "wind_u": forcings_t[:, step, :, :, 1],
                "wind_v": forcings_t[:, step, :, :, 2],
            }
            boundary_condition = targets_t[:, step].clone()
            boundary_condition[:, 1:-1, 1:-1, :, :] = 0.0
            step_mask = mask_t.squeeze(-1).squeeze(1).clone()
            step_mask[boundary_condition.sum(dim=(-2, -1)) > 0] = False
            spectra_next = model(spectra_next, environments, step_mask, boundary_condition)
            step_params = calculate_wave_parameters(
                spectra_next.detach().cpu().numpy(),
                freq,
                theta_deg,
                use_dask=False,
            )
            swh_steps.append(step_params["swh"])
            mwd_steps.append(step_params["mwd"])
            mwp_steps.append(step_params["mwp"])

    return {
        "swh": np.stack(swh_steps, axis=1),
        "mwd": np.stack(mwd_steps, axis=1),
        "mwp": np.stack(mwp_steps, axis=1),
    }


def _torch_rollout_device(model, batch, device: torch.device) -> torch.Tensor:
    spec_ini, forcings, bathy, targets, mask, _sparse_mask = batch
    spec_ini_t = spec_ini.float().to(device) if isinstance(spec_ini, torch.Tensor) else torch.from_numpy(spec_ini).float().to(device)
    forcings_t = forcings.float().to(device) if isinstance(forcings, torch.Tensor) else torch.from_numpy(forcings).float().to(device)
    bathy_t = bathy.float().to(device) if isinstance(bathy, torch.Tensor) else torch.from_numpy(bathy).float().to(device)
    targets_t = targets.float().to(device) if isinstance(targets, torch.Tensor) else torch.from_numpy(targets).float().to(device)
    mask_t = mask.bool().to(device) if isinstance(mask, torch.Tensor) else torch.from_numpy(mask).bool().to(device)

    spectra_next = torch.nan_to_num(spec_ini_t).squeeze(1)
    rollout = []
    for step in range(targets_t.shape[1]):
        environments = {
            "depth": bathy_t[:, step].squeeze(-1),
            "bathymetry": forcings_t[:, step, :, :, 0],
            "wind_u": forcings_t[:, step, :, :, 1],
            "wind_v": forcings_t[:, step, :, :, 2],
        }
        boundary_condition = targets_t[:, step].clone()
        boundary_condition[:, 1:-1, 1:-1, :, :] = 0.0
        step_mask = mask_t.squeeze(-1).squeeze(1).clone()
        step_mask[boundary_condition.sum(dim=(-2, -1)) > 0] = False
        spectra_next = model(spectra_next, environments, step_mask, boundary_condition)
        rollout.append(spectra_next)
    return torch.stack(rollout, dim=1)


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


def _mask_expand(mask: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.broadcast_to(mask[:, None, :, :], target.shape)


def _device_summary(value) -> str:
    if isinstance(value, jax.Array):
        return f"jax.Array(shape={value.shape}, dtype={value.dtype}, devices={[str(device) for device in sorted(value.devices(), key=str)]})"
    if isinstance(value, torch.Tensor):
        return f"torch.Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    if isinstance(value, np.ndarray):
        return f"np.ndarray(shape={value.shape}, dtype={value.dtype})"
    return f"{type(value).__name__}"


def _print_jax_runtime_debug(batch) -> None:
    staged_spec_ini = stage_value(batch[0])
    staged_forcings = stage_value(batch[1])
    staged_bathy = stage_value(batch[2])
    print(f"JAX backend: {jax.default_backend()}")
    print(f"JAX devices: {[str(device) for device in jax.devices()]}")
    print(f"JAX local devices: {[str(device) for device in jax.local_devices()]}")
    print(f"staged spec_ini: {_device_summary(staged_spec_ini)}")
    print(f"staged forcings: {_device_summary(staged_forcings)}")
    print(f"staged bathy: {_device_summary(staged_bathy)}")


def _print_jax_model_device_debug(model) -> None:
    state_leaves = [leaf for leaf in jax.tree_util.tree_leaves(nnx.state(model)) if isinstance(leaf, jax.Array)]
    if state_leaves:
        unique_devices = sorted({str(device) for leaf in state_leaves for device in leaf.devices()})
        print(f"JAX model array count: {len(state_leaves)}")
        print(f"JAX model devices: {unique_devices}")
        print(f"JAX model first leaf: {_device_summary(state_leaves[0])}")
    else:
        print("JAX model array count: 0")

    metadata_devices = {
        key: sorted(str(device) for device in value.devices())
        for key, value in model.metadata.items()
        if isinstance(value, jax.Array)
    }
    print(f"JAX model metadata devices: {metadata_devices}")


def _make_synced_models_on_jax_device(config_name: str = CONFIG_NAME):
    if jax.default_backend() == "gpu":
        target_device = jax.devices("gpu")[0]
        with jax.default_device(target_device):
            torch_model, jax_model = _make_synced_models(config_name=config_name)
            return torch_model, jax_model
    return _make_synced_models(config_name=config_name)


def _expected_transfer_breakdown(batch, include_stokes: bool = False) -> dict[str, int]:
    targets = np.asarray(batch[3])
    batch_size, lead_time, nlon, nlat = targets.shape[:4]
    scalar_field_bytes = batch_size * lead_time * nlon * nlat * np.dtype(np.float32).itemsize
    scalar_field_count = 3 + (2 if include_stokes else 0)
    stability_bytes = batch_size * lead_time * np.dtype(np.uint8).itemsize
    return {
        "pred_params_bytes": scalar_field_count * scalar_field_bytes,
        "label_params_bytes": scalar_field_count * scalar_field_bytes,
        "stability_bytes": stability_bytes,
        "total_bytes": scalar_field_count * scalar_field_bytes * 2 + stability_bytes,
        "total_count": scalar_field_count * 2 + 1,
    }


def _synchronize_torch(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _benchmark_torch_rollout(model, batch, device: torch.device) -> tuple[float, tuple[int, ...]]:
    start = time.perf_counter()
    result = _torch_rollout_device(model, batch, device)
    _synchronize_torch(device)
    elapsed = time.perf_counter() - start
    return elapsed, tuple(result.shape)


def _stage_torch_rollout_batch(batch, device: torch.device):
    spec_ini, forcings, bathy, targets, mask, _ = batch
    return (
        spec_ini.float().to(device) if isinstance(spec_ini, torch.Tensor) else torch.from_numpy(spec_ini).float().to(device),
        forcings.float().to(device) if isinstance(forcings, torch.Tensor) else torch.from_numpy(forcings).float().to(device),
        bathy.float().to(device) if isinstance(bathy, torch.Tensor) else torch.from_numpy(bathy).float().to(device),
        targets.float().to(device) if isinstance(targets, torch.Tensor) else torch.from_numpy(targets).float().to(device),
        mask.bool().to(device) if isinstance(mask, torch.Tensor) else torch.from_numpy(mask).bool().to(device),
    )


def _benchmark_torch_rollout_staged(model, staged_batch, device: torch.device) -> tuple[float, tuple[int, ...]]:
    spec_ini_t, forcings_t, bathy_t, targets_t, mask_t = staged_batch
    start = time.perf_counter()
    spectra_next = torch.nan_to_num(spec_ini_t).squeeze(1)
    rollout = []
    for step in range(targets_t.shape[1]):
        environments = {
            "depth": bathy_t[:, step].squeeze(-1),
            "bathymetry": forcings_t[:, step, :, :, 0],
            "wind_u": forcings_t[:, step, :, :, 1],
            "wind_v": forcings_t[:, step, :, :, 2],
        }
        boundary_condition = targets_t[:, step].clone()
        boundary_condition[:, 1:-1, 1:-1, :, :] = 0.0
        step_mask = mask_t.squeeze(-1).squeeze(1).clone()
        step_mask[boundary_condition.sum(dim=(-2, -1)) > 0] = False
        spectra_next = model(spectra_next, environments, step_mask, boundary_condition)
        rollout.append(spectra_next)
    result = torch.stack(rollout, dim=1)
    _synchronize_torch(device)
    elapsed = time.perf_counter() - start
    return elapsed, tuple(result.shape)


def _benchmark_jax_rollout(model, batch) -> tuple[float, tuple[int, ...], str]:
    spec_ini, forcings, bathy, targets, mask, _ = batch
    start = time.perf_counter()
    result = rollout_batch(
        model,
        spectra_init=stage_value(spec_ini),
        forcings=stage_value(forcings),
        bathy=stage_value(bathy),
        targets=stage_value(targets),
        mask=stage_value(mask),
        input_norm=None,
    )
    result = jax.block_until_ready(result)
    elapsed = time.perf_counter() - start
    devices = [str(device) for device in sorted(result.devices(), key=str)]
    return elapsed, tuple(result.shape), str(devices)


def _benchmark_jax_rollout_staged(model, staged_batch) -> tuple[float, tuple[int, ...], str]:
    spec_ini, forcings, bathy, targets, mask = staged_batch
    start = time.perf_counter()
    result = rollout_batch(
        model,
        spectra_init=spec_ini,
        forcings=forcings,
        bathy=bathy,
        targets=targets,
        mask=mask,
        input_norm=None,
    )
    result = jax.block_until_ready(result)
    elapsed = time.perf_counter() - start
    devices = [str(device) for device in sorted(result.devices(), key=str)]
    return elapsed, tuple(result.shape), str(devices)


def _stage_jax_rollout_batch(batch):
    spec_ini, forcings, bathy, targets, mask, _ = batch
    return (
        stage_value(spec_ini),
        stage_value(forcings),
        stage_value(bathy),
        stage_value(targets),
        stage_value(mask),
    )


@pytest.mark.consistency
def test_iwp_calculation_consistency():
    batch = _load_real_demo_batch(lead_time=3, sample_index=0)
    spectra = np.asarray(batch[3])
    freq = _freq()
    theta_deg = _theta_deg()

    torch_like = calculate_wave_parameters(spectra, freq, theta_deg, use_dask=False)
    jax_out = jax.device_get(compute_wave_parameters_jax(spectra, freq, theta_deg, theta_in_degrees=True))

    np.testing.assert_allclose(jax_out["swh"], torch_like["swh"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(jax_out["mwd"], torch_like["mwd"], atol=1e-3, rtol=1e-5)
    np.testing.assert_allclose(jax_out["mwp"], torch_like["mwp"], atol=1e-5, rtol=1e-5)


@pytest.mark.consistency
def test_e2e_inference_48h():
    torch_model, jax_model = _make_synced_models_on_jax_device(config_name=CONFIG_NAME)
    batch = _load_real_demo_batch(lead_time=48, sample_index=0)
    if jax.default_backend() == "gpu":
        with jax.default_device(jax.devices("gpu")[0]):
            _set_demo_wave_environment(torch_model, jax_model)
    else:
        _set_demo_wave_environment(torch_model, jax_model)
    theta_deg = _theta_deg()
    freq = _freq()
    torch_params = _torch_rollout_wave_parameters(torch_model, batch, freq, theta_deg)

    _print_jax_runtime_debug(batch)
    _print_jax_model_device_debug(jax_model)
    jax_result = run_batch_inference(
        jax_model,
        batch,
        freq=freq,
        theta_deg=theta_deg,
        include_stokes=False,
        export_predictions=False,
        export_param_outputs=True,
        transfer_stats={"host_transfer_count": 0, "host_transfer_bytes": 0},
    )

    mask = _mask_expand(np.squeeze(batch[4], axis=(1, -1)), torch_params["swh"])
    swh_rmse = _rmse_masked(jax_result["pred_params"]["swh"], torch_params["swh"], mask)
    mwd_rmse = _circular_rmse_deg_masked(jax_result["pred_params"]["mwd"], torch_params["mwd"], mask)
    mwp_rmse = _rmse_masked(jax_result["pred_params"]["mwp"], torch_params["mwp"], mask)

    print(f"result predictions: {_device_summary(jax_result['predictions'])}")
    print(f"result pred_params type: {type(jax_result['pred_params']).__name__}")
    print(f"swh_rmse: {swh_rmse}, mwd_rmse: {mwd_rmse}, mwp_rmse: {mwp_rmse}")

    assert swh_rmse < 1
    assert mwd_rmse < 20
    assert mwp_rmse < 1


@pytest.mark.slow
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires JAX GPU runtime")
def test_inference_host_transfer_budget_gpu():
    _torch_model, jax_model = _make_synced_models_on_jax_device(config_name=CONFIG_NAME)
    batch = _load_real_demo_batch(lead_time=48, sample_index=0)
    with jax.default_device(jax.devices("gpu")[0]):
        _set_demo_wave_environment(_torch_model, jax_model)
    transfer_stats = {"host_transfer_count": 0, "host_transfer_bytes": 0}
    expected_breakdown = _expected_transfer_breakdown(batch, include_stokes=False)

    _print_jax_runtime_debug(batch)
    _print_jax_model_device_debug(jax_model)

    result = run_batch_inference(
        jax_model,
        batch,
        freq=_freq(),
        theta_deg=_theta_deg(),
        include_stokes=False,
        export_predictions=False,
        export_labels=False,
        transfer_stats=transfer_stats,
    )

    print(f"result predictions: {_device_summary(result['predictions'])}")
    print(f"result labels: {_device_summary(result['labels'])}")
    print(f"result pred_params type: {type(result['pred_params']).__name__}")
    print(f"result label_params type: {type(result['label_params']).__name__}")
    print(f"result stability type: {type(result['stability']).__name__}")
    print(f"transfer_stats: {transfer_stats}")
    print(f"expected_transfer_breakdown: {expected_breakdown}")

    assert transfer_stats["host_transfer_count"] <= TRANSFER_BUDGET_COUNT, (
        f"host transfer count {transfer_stats['host_transfer_count']} exceeds budget {TRANSFER_BUDGET_COUNT}; "
        f"expected breakdown={expected_breakdown}"
    )
    assert transfer_stats["host_transfer_bytes"] <= TRANSFER_BUDGET_BYTES, (
        f"host transfer bytes {transfer_stats['host_transfer_bytes']} exceed budget {TRANSFER_BUDGET_BYTES}; "
        f"expected breakdown={expected_breakdown}. "
        "run_batch_inference currently device_to_host()s pred_params, label_params and stability even when export_predictions/export_labels are False."
    )


@pytest.mark.slow
@pytest.mark.skipif(jax.default_backend() != "gpu", reason="requires JAX GPU runtime")
def test_inference_runtime_benchmark_gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires Torch CUDA runtime")

    torch_model, jax_model = _make_synced_models_on_jax_device(config_name=CONFIG_NAME)
    batch = _load_real_demo_batch(lead_time=48, sample_index=0)
    with jax.default_device(jax.devices("gpu")[0]):
        _set_demo_wave_environment(torch_model, jax_model)

    torch_device = torch.device("cuda:0")
    torch_model = torch_model.to(torch_device)
    torch_model.eval()

    _print_jax_runtime_debug(batch)
    _print_jax_model_device_debug(jax_model)
    print(f"Torch CUDA available: {torch.cuda.is_available()}")
    print(f"Torch CUDA device count: {torch.cuda.device_count()}")
    print(f"Torch benchmark device: {torch_device}")
    print(f"Torch device name: {torch.cuda.get_device_name(torch_device)}")

    staged_batch = _stage_jax_rollout_batch(batch)
    staged_torch_batch = _stage_torch_rollout_batch(batch, torch_device)

    with torch.no_grad():
        torch_warmup_s, torch_shape_warmup = _benchmark_torch_rollout(torch_model, batch, torch_device)
        jax_warmup_s, jax_shape_warmup, jax_devices_warmup = _benchmark_jax_rollout(jax_model, batch)
        torch_steady_s, torch_shape = _benchmark_torch_rollout(torch_model, batch, torch_device)
        torch_compute_only_s, torch_compute_shape = _benchmark_torch_rollout_staged(torch_model, staged_torch_batch, torch_device)
        jax_steady_s, jax_shape, jax_devices = _benchmark_jax_rollout(jax_model, batch)
        jax_compute_only_s, jax_compute_shape, jax_compute_devices = _benchmark_jax_rollout_staged(jax_model, staged_batch)

    print(f"Torch warmup rollout: {torch_warmup_s:.6f}s, shape={torch_shape_warmup}")
    print(f"JAX warmup rollout: {jax_warmup_s:.6f}s, shape={jax_shape_warmup}, devices={jax_devices_warmup}")
    print(f"Torch steady rollout: {torch_steady_s:.6f}s, shape={torch_shape}")
    print(f"Torch compute-only rollout: {torch_compute_only_s:.6f}s, shape={torch_compute_shape}")
    print(f"Torch staging+copy overhead: {torch_steady_s - torch_compute_only_s:.6f}s")
    print(f"JAX steady rollout: {jax_steady_s:.6f}s, shape={jax_shape}, devices={jax_devices}")
    print(f"JAX compute-only rollout: {jax_compute_only_s:.6f}s, shape={jax_compute_shape}, devices={jax_compute_devices}")
    print(f"JAX staging+copy overhead: {jax_steady_s - jax_compute_only_s:.6f}s")
    print(f"JAX/Torch steady ratio: {jax_steady_s / torch_steady_s:.6f}")
    print(f"JAX/Torch compute-only ratio: {jax_compute_only_s / torch_compute_only_s:.6f}")

    assert torch_shape == jax_shape
    assert torch_shape == torch_compute_shape
    assert torch_shape == jax_compute_shape
    assert torch_steady_s > 0.0
    assert torch_compute_only_s > 0.0
    assert jax_steady_s > 0.0
    assert jax_compute_only_s > 0.0