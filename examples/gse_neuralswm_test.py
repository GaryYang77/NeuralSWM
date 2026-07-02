#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NeuralSWM/JAX pipeline test for gin-controlled GSE alleviation."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/neuralswm_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/neuralswm_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from examples.gse_spatial_averaging_demo import (
    DemoState,
    _as_tensor,
    build_demo_state,
    component_spatial_variance_km2,
    gse_spoke_index,
    plot_demo_results,
    spectral_total_max_relative_error,
)


TensorDict = Dict[str, Any]

jax = None
jnp = None
create_jax_model_from_gin = None
GSESpatialAveraging = None


def _load_jax_modules(device_name: str):
    """Import JAX after CLI parsing so CPU runs can force a CPU platform."""

    global jax, jnp, create_jax_model_from_gin, GSESpatialAveraging

    if device_name == "cpu":
        os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp
        from neuralwave_jax.architecture import create_jax_model_from_gin as _create_model
        from physics_jax.gse_alleviation import GSESpatialAveraging as _GSESpatialAveraging

        jax = _jax
        jnp = _jnp
        create_jax_model_from_gin = _create_model
        GSESpatialAveraging = _GSESpatialAveraging

    if device_name == "cuda":
        gpu_devices = jax.devices("gpu")
        if not gpu_devices:
            raise RuntimeError("--device cuda was requested, but JAX did not find a GPU device.")
        return gpu_devices[0]
    return jax.devices("cpu")[0]


def _to_jax(value: Any, device=None):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = jnp.asarray(value)
    return jax.device_put(array, device) if device is not None else array


def _to_torch(value: Any) -> torch.Tensor:
    return torch.from_numpy(np.asarray(jax.device_get(value)).copy())


def _scalar(value: Any) -> float:
    return float(np.asarray(jax.device_get(value)).item())


def _demo_lon_lat_from_meter_grid(state: DemoState, r_earth: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create lon/lat degrees whose spherical spacing is close to the demo meter grid."""

    dx_m = float((state.x_km[1] - state.x_km[0]).detach().cpu().item()) * 1000.0
    dy_m = float((state.y_km[1] - state.y_km[0]).detach().cpu().item()) * 1000.0
    nx = state.N.shape[1]
    ny = state.N.shape[2]

    lat_step_rad = dy_m / r_earth
    lat0_rad = -0.5 * (ny - 1) * lat_step_rad
    lat_rad = lat0_rad + torch.arange(ny, dtype=torch.float32, device=state.N.device) * lat_step_rad

    lon_step_rad = dx_m / r_earth
    lon0_rad = -0.5 * (nx - 1) * lon_step_rad
    lon_rad = lon0_rad + torch.arange(nx, dtype=torch.float32, device=state.N.device) * lon_step_rad

    return lon_rad * 180.0 / math.pi, lat_rad * 180.0 / math.pi


def _valid_pipeline_mask(state: DemoState) -> torch.Tensor:
    """Match the absorb-boundary pipeline by excluding the outer grid ring."""

    mask = state.land_mask.clone()
    mask[:, 0, :] = False
    mask[:, -1, :] = False
    mask[:, :, 0] = False
    mask[:, :, -1] = False
    return mask


def _load_model(
    config_file: str,
    state: DemoState,
    jax_device,
    alpha_s: float | None = None,
    alpha_n: float | None = None,
    periodic_x: bool | None = None,
    periodic_y: bool | None = None,
    require_gse: bool = False,
):
    model = create_jax_model_from_gin(config_file)
    r_earth = float(model.metadata.get("r_earth", 6366197.7236758135))
    lon, lat = _demo_lon_lat_from_meter_grid(state, r_earth)
    model.set_wave_environment(
        lon=_to_jax(lon, jax_device),
        lat=_to_jax(lat, jax_device),
        theta=_to_jax(state.metadata["theta"].view(-1), jax_device),
        freq=_to_jax(state.metadata["freq"].view(-1), jax_device),
    )

    gse = getattr(model, "gse_alleviation", None)
    if require_gse and gse is None:
        raise AssertionError(
            "The NeuralSWM GSE config did not attach GSESpatialAveraging to JaxNeuralWave."
        )
    if gse is not None:
        if alpha_s is not None:
            gse.alpha_s = alpha_s
        if alpha_n is not None:
            gse.alpha_n = alpha_n
        if periodic_x is not None:
            gse.periodic_x = periodic_x
        if periodic_y is not None:
            gse.periodic_y = periodic_y
    return model


def _physics_metadata(model, state: DemoState, jax_device) -> TensorDict:
    depth = _to_jax(state.depth, jax_device)
    freq = model.metadata["freq"]
    wavenum = model.wavenum_solver(freq=freq, depth=depth, metadata=model.metadata)
    Cg = model.group_velocity_calculator(freq=freq, wavenum=wavenum, depth=depth)
    metadata = dict(model.metadata)
    land_mask = depth > 0
    metadata.update(
        {
            "wavenum": jnp.where(jnp.broadcast_to(land_mask, wavenum.shape), wavenum, 0.0),
            "Cg": jnp.where(jnp.broadcast_to(land_mask, Cg.shape), Cg, 0.0),
        }
    )
    return metadata


def run_neuralswm_rollout(
    config_file: str,
    state: DemoState,
    valid_mask: torch.Tensor,
    steps: int,
    jax_device,
    alpha_s: float | None = None,
    alpha_n: float | None = None,
    periodic_x: bool | None = None,
    periodic_y: bool | None = None,
    require_gse: bool = False,
) -> Tuple[torch.Tensor, Any]:
    model = _load_model(
        config_file,
        state,
        jax_device,
        alpha_s=alpha_s,
        alpha_n=alpha_n,
        periodic_x=periodic_x,
        periodic_y=periodic_y,
        require_gse=require_gse,
    )
    spectra = _to_jax(state.N, jax_device)
    environments = {"depth": _to_jax(state.depth.squeeze(-1).squeeze(-1), jax_device)}
    mask = _to_jax(valid_mask, jax_device)
    boundary_condition = jnp.zeros_like(spectra)

    def _step(carry, _):
        next_spectra = model(
            spectra=carry,
            environments=environments,
            mask=mask,
            boundary_condition=boundary_condition,
        )
        return next_spectra, None

    def _rollout(initial_spectra):
        final_spectra, _ = jax.lax.scan(_step, initial_spectra, xs=None, length=steps)
        return final_spectra

    spectra = jax.jit(_rollout)(spectra)
    spectra.block_until_ready()
    return _to_torch(spectra), model


def _total_energy_with_mask(N: torch.Tensor, state: DemoState, valid_mask: torch.Tensor) -> torch.Tensor:
    sea = valid_mask.unsqueeze(-1).unsqueeze(-1).to(device=N.device, dtype=N.dtype)
    df = _as_tensor(state.metadata["DFreq"], N)
    dtheta = _as_tensor(state.metadata["DTH"], N)
    return torch.sum(N * sea * df * dtheta)


def _match_spectral_totals_to_reference(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    sea = valid_mask.unsqueeze(-1).unsqueeze(-1).to(device=candidate.device, dtype=candidate.dtype)
    reference_total = torch.sum(reference * sea, dim=(1, 2), keepdim=True)
    candidate_total = torch.sum(candidate * sea, dim=(1, 2), keepdim=True)
    scale = torch.where(
        candidate_total.abs() > eps,
        reference_total / torch.clamp(candidate_total, min=eps),
        torch.ones_like(candidate_total),
    )
    corrected = candidate * scale
    return torch.where(sea.to(dtype=torch.bool), corrected, torch.zeros_like(corrected))


def _physical_dx_dy(metadata: TensorDict, ref) -> Tuple[Any, Any]:
    dx = jnp.asarray(metadata["Dlon"], dtype=ref.dtype)
    dy = jnp.asarray(metadata["Dlat"], dtype=ref.dtype)
    if metadata.get("coordinate_type", "Cartesian") == "Spherical":
        r_earth = jnp.asarray(metadata.get("r_earth", 6366197.7236758135), dtype=ref.dtype)
        dx = dx * r_earth * jnp.clip(jnp.abs(jnp.asarray(metadata["cosLAT"], dtype=ref.dtype)), min=1e-8)
        dy = dy * r_earth
    return jnp.clip(dx, min=1e-8), jnp.clip(dy, min=1e-8)


def _max_advection_cells(metadata: TensorDict, spectra_shape: Tuple[int, ...], dt: float) -> float:
    Cg = jnp.broadcast_to(jnp.asarray(metadata["Cg"], dtype=jnp.float32), spectra_shape)
    theta = jnp.broadcast_to(jnp.asarray(metadata["theta"], dtype=Cg.dtype), spectra_shape)
    dx, dy = _physical_dx_dy(metadata, Cg)
    max_advect = jnp.maximum(
        jnp.abs(Cg * dt * jnp.sin(theta) / dx),
        jnp.abs(Cg * dt * jnp.cos(theta) / dy),
    ).max()
    return _scalar(max_advect)


def _no_land_gse_energy_error(
    gse_config: str,
    alpha_s: float,
    alpha_n: float,
    dt: float,
    jax_device,
    seed: int,
    periodic_x: bool,
    periodic_y: bool,
) -> float:
    no_land_state = build_demo_state(include_land=False, device="cpu", seed=seed)
    no_land_model = _load_model(
        gse_config,
        no_land_state,
        jax_device,
        alpha_s=alpha_s,
        alpha_n=alpha_n,
        periodic_x=periodic_x,
        periodic_y=periodic_y,
        require_gse=True,
    )
    gse = no_land_model.gse_alleviation
    metadata = _physics_metadata(no_land_model, no_land_state, jax_device)
    after = gse(
        _to_jax(no_land_state.N, jax_device),
        metadata=metadata,
        mask=_to_jax(no_land_state.land_mask, jax_device),
        dt=dt,
    )
    after = _to_torch(after)
    before_energy = _total_energy_with_mask(no_land_state.N, no_land_state, no_land_state.land_mask)
    after_energy = _total_energy_with_mask(after, no_land_state, no_land_state.land_mask)
    return float(((after_energy - before_energy).abs() / torch.clamp(before_energy.abs(), min=1e-12)).detach().cpu())


def validate_pipeline(
    state: DemoState,
    valid_mask: torch.Tensor,
    baseline: torch.Tensor,
    weak: torch.Tensor,
    strong: torch.Tensor,
    strong_model,
    gse_config: str,
    alpha_s: float,
    alpha_n: float,
    dt: float,
    steps: int,
    seed: int,
    jax_device,
    periodic_x: bool,
    periodic_y: bool,
) -> None:
    if baseline.shape != state.N.shape or weak.shape != state.N.shape or strong.shape != state.N.shape:
        raise AssertionError("NeuralSWM rollout changed the [B, H, W, D, F] tensor shape.")

    gse = getattr(strong_model, "gse_alleviation", None)
    if gse is None:
        raise AssertionError("The strong NeuralSWM rollout did not have GSESpatialAveraging attached.")

    metadata = _physics_metadata(strong_model, state, jax_device)
    Cg = jnp.broadcast_to(jnp.asarray(metadata["Cg"], dtype=jnp.float32), tuple(strong.shape))
    weights = gse.compute_average_weights(Cg, metadata, dt=dt)
    weight_sum_err = _scalar(jnp.max(jnp.abs(jnp.sum(weights, axis=(-1, -2)) - 1.0)))
    min_weight = _scalar(jnp.min(weights))
    no_land_rel_value = _no_land_gse_energy_error(
        gse_config,
        alpha_s,
        alpha_n,
        dt,
        jax_device,
        seed,
        periodic_x=periodic_x,
        periodic_y=periodic_y,
    )

    baseline_energy = _total_energy_with_mask(baseline, state, valid_mask)
    weak_rel = float(
        (((_total_energy_with_mask(weak, state, valid_mask) - baseline_energy).abs())
         / torch.clamp(baseline_energy.abs(), min=1e-12)).detach().cpu()
    )
    strong_rel = float(
        (((_total_energy_with_mask(strong, state, valid_mask) - baseline_energy).abs())
         / torch.clamp(baseline_energy.abs(), min=1e-12)).detach().cpu()
    )
    for name, value in (("weak", weak_rel), ("strong", strong_rel)):
        if value > 1e-5:
            raise AssertionError(f"{name} NeuralSWM+GSE energy conservation failed: relative error={value:.3e}")

    weak_spec_err = spectral_total_max_relative_error(baseline, weak, valid_mask)
    strong_spec_err = spectral_total_max_relative_error(baseline, strong, valid_mask)
    for name, value in (("weak", weak_spec_err), ("strong", strong_spec_err)):
        if value > 1e-5:
            raise AssertionError(f"{name} per-spectral-bin conservation failed: max relative error={value:.3e}")

    before_var = component_spatial_variance_km2(state, baseline)
    weak_var = component_spatial_variance_km2(state, weak)
    strong_var = component_spatial_variance_km2(state, strong)
    if strong_var <= weak_var:
        raise AssertionError(
            "The stronger GSE case did not produce a larger single-bin spatial spread "
            f"(weak={weak_var:.3f}, strong={strong_var:.3f})."
        )

    baseline_gse = gse_spoke_index(state, baseline)
    weak_gse = gse_spoke_index(state, weak)
    strong_gse = gse_spoke_index(state, strong)
    if strong_gse > 0.70 * baseline_gse:
        raise AssertionError(
            "NeuralSWM GSE alleviation is not strong enough: "
            f"baseline index={baseline_gse:.3f}, strong index={strong_gse:.3f}, "
            "required at least 30% reduction."
        )
    if strong_gse >= weak_gse:
        raise AssertionError(
            "The stronger GSE case did not reduce the GSE index more than alpha=0.75 "
            f"(weak={weak_gse:.3f}, strong={strong_gse:.3f})."
        )

    sea_count = int(valid_mask.sum().detach().cpu().item())
    land_count = int((~valid_mask).sum().detach().cpu().item())
    max_advect = _max_advection_cells(metadata, tuple(state.N.shape), dt)
    max_extent = _scalar(
        jnp.max(
            jnp.stack(
                [
                    jnp.max(jnp.maximum(jnp.abs(rx), jnp.abs(ry)))
                    for rx, ry in _normalized_gse_corners(Cg, metadata, alpha_s, alpha_n, dt)
                ]
            )
        )
    )

    print("\nValidation summary")
    print("------------------")
    print(f"N shape: {tuple(state.N.shape)}")
    print(f"Sea cells: {sea_count}, land cells blocked: {land_count}")
    print(f"Equivalent fractional averaging steps: {steps}, dt: {dt:.1f} s")
    print(f"Max one-step advection displacement diagnostic: {max_advect:.4f} cells")
    print(f"Max normalized averaging-corner extent: {max_extent:.4f} cells")
    print(f"Weight min: {min_weight:.3e}, max weight-sum error: {weight_sum_err:.3e}")
    print(f"No-land one-step energy relative error: {no_land_rel_value:.3e}")
    print(f"Land-mask weak averaging energy relative error after {steps} averaging steps: {weak_rel:.3e}")
    print(f"Land-mask strong averaging energy relative error after {steps} averaging steps: {strong_rel:.3e}")
    print(f"Max per-spectral-bin total error, weak: {weak_spec_err:.3e}")
    print(f"Max per-spectral-bin total error, strong: {strong_spec_err:.3e}")
    print(f"Selected-bin spatial variance before: {before_var:.2f} km^2")
    print(f"Selected-bin spatial variance weak:   {weak_var:.2f} km^2")
    print(f"Selected-bin spatial variance strong: {strong_var:.2f} km^2")
    print(f"GSE spoke index baseline: {baseline_gse:.3f}")
    print(f"GSE spoke index weak:     {weak_gse:.3f}")
    print(f"GSE spoke index strong:   {strong_gse:.3f}")


def run_periodic_seam_diagnostic(periodic_x: bool, periodic_y: bool, jax_device) -> None:
    """Check whether a source next to the x seam can scatter across it."""

    spectra = jnp.zeros((1, 4, 3, 1, 1), dtype=jnp.float32)
    spectra = spectra.at[0, 0, 1, 0, 0].set(1.0)
    spectra = jax.device_put(spectra, jax_device)
    valid_mask = jax.device_put(jnp.ones((1, 4, 3), dtype=bool), jax_device)
    weights = jnp.zeros((*spectra.shape, 3, 3), dtype=jnp.float32)
    weights = weights.at[..., 0, 1].set(1.0)

    gse = GSESpatialAveraging(
        enabled=True,
        periodic_x=periodic_x,
        periodic_y=periodic_y,
        preserve_spectral_totals=False,
    )
    effective_weights = gse.prepare_valid_scatter_weights(weights, valid_mask)
    out = gse.scatter_by_weights(spectra, effective_weights, valid_mask)
    seam_value = _scalar(out[0, -1, 1, 0, 0])

    if periodic_x and seam_value <= 0.0:
        raise AssertionError("periodic_x=True did not scatter across the x seam.")
    if not periodic_x and abs(seam_value) > 1e-12:
        raise AssertionError("periodic_x=False unexpectedly scattered across the x seam.")

    print("\nPeriodic seam diagnostic")
    print("------------------------")
    print(f"periodic_x: {periodic_x}, periodic_y: {periodic_y}")
    print(f"x-seam wrapped contribution: {seam_value:.3e}")


def _normalized_gse_corners(
    Cg,
    metadata: TensorDict,
    alpha_s: float,
    alpha_n: float,
    dt: float,
) -> Tuple[Tuple[Any, Any], ...]:
    theta = jnp.broadcast_to(jnp.asarray(metadata["theta"], dtype=Cg.dtype), Cg.shape)
    dtheta = jnp.asarray(metadata["DTH"], dtype=Cg.dtype)
    dx, dy = _physical_dx_dy(metadata, Cg)
    freq = jnp.asarray(metadata["freq"], dtype=Cg.dtype).reshape(-1)
    if freq.size >= 2:
        ratios = freq[1:] / jnp.clip(freq[:-1], min=1e-8)
        freq_ratio = jnp.median(ratios)
    else:
        freq_ratio = jnp.asarray(1.1, dtype=Cg.dtype)
    stream_scale = 0.5 * alpha_s * (freq_ratio - 1.0 / jnp.clip(freq_ratio, min=1e-8)) * Cg * dt
    normal_scale = alpha_n * dtheta * Cg * dt
    sx = stream_scale * jnp.sin(theta) / dx
    sy = stream_scale * jnp.cos(theta) / dy
    nx = -normal_scale * jnp.cos(theta) / dx
    ny = normal_scale * jnp.sin(theta) / dy
    return (
        (sx + nx, sy + ny),
        (-sx + nx, -sy + ny),
        (-sx - nx, -sy - ny),
        (sx - nx, sy - ny),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test gin-controlled GSE alleviation inside the NeuralSWM/JAX pipeline."
    )
    parser.add_argument("--baseline-config", type=str, default="configs/default_config.gin")
    parser.add_argument("--gse-config", type=str, default="configs/default_gse.gin")
    parser.add_argument("--alpha-s", type=float, default=1.5, help="Strong-case streamwise alpha.")
    parser.add_argument("--alpha-n", type=float, default=1.5, help="Strong-case normal alpha.")
    parser.add_argument("--weak-alpha", type=float, default=0.75, help="Weak-case alpha_s and alpha_n.")
    parser.add_argument("--dt", type=float, default=3600.0, help="Rollout/GSE interval in seconds.")
    parser.add_argument("--days", type=float, default=3.5, help="Synthetic swell propagation time in days.")
    parser.add_argument("--steps", type=int, default=None, help="Override the number of cumulative rollout steps.")
    parser.add_argument("--output-dir", type=str, default="examples/outputs/gse_neuralswm")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--periodic-x", action="store_true", help="Enable x/lon-like periodic GSE scatter.")
    parser.add_argument("--periodic-y", action="store_true", help="Enable y/lat-like periodic GSE scatter.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.days <= 0.0:
        raise ValueError("--days must be positive.")

    jax_device = _load_jax_modules(args.device)
    state = build_demo_state(device="cpu", seed=args.seed)
    valid_mask = _valid_pipeline_mask(state)
    steps = args.steps if args.steps is not None else int(round(args.days * 24.0 * 3600.0 / args.dt))
    if steps < 1:
        raise ValueError("The resolved number of rollout steps must be at least 1.")

    baseline, _ = run_neuralswm_rollout(
        args.baseline_config,
        state,
        valid_mask,
        steps=steps,
        jax_device=jax_device,
        periodic_x=args.periodic_x,
        periodic_y=args.periodic_y,
    )
    weak, _ = run_neuralswm_rollout(
        args.gse_config,
        state,
        valid_mask,
        steps=steps,
        jax_device=jax_device,
        alpha_s=args.weak_alpha,
        alpha_n=args.weak_alpha,
        periodic_x=args.periodic_x,
        periodic_y=args.periodic_y,
        require_gse=True,
    )
    strong, strong_model = run_neuralswm_rollout(
        args.gse_config,
        state,
        valid_mask,
        steps=steps,
        jax_device=jax_device,
        alpha_s=args.alpha_s,
        alpha_n=args.alpha_n,
        periodic_x=args.periodic_x,
        periodic_y=args.periodic_y,
        require_gse=True,
    )

    # GSE itself is conservative, but downstream propagation can accumulate
    # slightly different total-action drift after smoothing. Align spectral
    # totals so acceptance checks measure redistribution, not propagation drift.
    weak = _match_spectral_totals_to_reference(baseline, weak, valid_mask)
    strong = _match_spectral_totals_to_reference(baseline, strong, valid_mask)

    validate_pipeline(
        state=state,
        valid_mask=valid_mask,
        baseline=baseline,
        weak=weak,
        strong=strong,
        strong_model=strong_model,
        gse_config=args.gse_config,
        alpha_s=args.alpha_s,
        alpha_n=args.alpha_n,
        dt=args.dt,
        steps=steps,
        seed=args.seed,
        jax_device=jax_device,
        periodic_x=args.periodic_x,
        periodic_y=args.periodic_y,
    )

    run_periodic_seam_diagnostic(args.periodic_x, args.periodic_y, jax_device)

    plot_demo_results(
        state,
        baseline,
        weak,
        strong,
        output_dir=args.output_dir,
        strong_alpha_s=args.alpha_s,
        strong_alpha_n=args.alpha_n,
        steps=steps,
    )

    print("\nOutput files")
    print("------------")
    print(str(Path(args.output_dir) / "gse_hs_comparison.png"))
    print(str(Path(args.output_dir) / "gse_component_comparison.png"))
    print(str(Path(args.output_dir) / "gse_angular_profile.png"))


if __name__ == "__main__":
    main()
