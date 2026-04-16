# -*- coding: utf-8 -*-
"""
Generate PyTorch reference baselines for NeuralWave JAX migration.

This script creates fixed-input forward propagation results for 5 standard
configurations, saving inputs/outputs/intermediate states as .npz files.
These serve as the "gold standard" throughout the entire migration.

Usage:
    cd NeuralWave-JAX
    python tests/generate_torch_baseline.py

Gate: G0
IMPORTANT: This script should only be run ONCE during Gate 0.
           After that, the baseline files must NOT be modified.
"""

import os
import sys
import json
import math
import numpy as np
import torch
import gin

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# Import all gin-configurable modules (order matters for gin registration)
from neuralwave import (
    architecture, encoders, decoders,
    parameterizations, transforms, mappers, embeddings
)
from waden_hpc import (
    integrator, tendencies, flux_calculation,
    physics_calculation, boundary_process
)
from networks import mlp_custom

FIXTURES_DIR = os.path.join(PROJECT_ROOT, "tests", "fixtures")

# Standard configurations used for baseline-driven consistency tests.
STANDARD_CONFIGS = [
    "standard_configs/default_config.gin",
    "standard_configs/model_unetParam_c5.gin",
    "standard_configs/model_unetParam_c5_sampling.gin",
    "standard_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin",
    "standard_configs/model_mlpParam_c5_sdnEmb2_NNTend_sampling.gin",
]

# Fixed random seed for reproducibility
SEED = 42

# Fixed spatial/spectral grid sizes for baseline generation
# These are representative sizes — small enough for CPU testing
# NeuralWave convention: spectra shape is [B, Nlon, Nlat, D, F]
#   dim=1 -> longitude (Nlon), dim=2 -> latitude (Nlat)
B = 2        # batch size
Nlon = 45    # longitude points (dim=1)
Nlat = 37    # latitude points (dim=2)
D = 24       # directions (theta)
F = 30       # frequencies


def config_short_name(config_path: str) -> str:
    """Extract a short name from a config path for file naming."""
    basename = os.path.splitext(os.path.basename(config_path))[0]
    return basename


def generate_fixed_inputs(seed: int = SEED) -> dict:
    """Generate deterministic fixed inputs for baseline computation.

    NeuralWave convention: [B, Nlon, Nlat, D, F]
    Returns a dict of numpy arrays (to be converted to torch as needed).
    """
    rng = np.random.RandomState(seed)

    # Wave spectra: non-negative values (physical constraint)
    spectra = np.abs(rng.randn(B, Nlon, Nlat, D, F).astype(np.float32)) * 0.01

    # Boundary condition: same shape as spectra
    boundary_condition = np.abs(rng.randn(B, Nlon, Nlat, D, F).astype(np.float32)) * 0.001

    # Mask: 1 for sea, 0 at boundaries (boolean for torch.where compatibility)
    mask = np.ones((B, Nlon, Nlat), dtype=np.bool_)
    mask[:, 0, :] = False    # lon boundary
    mask[:, -1, :] = False   # lon boundary
    mask[:, :, 0] = False    # lat boundary
    mask[:, :, -1] = False   # lat boundary
    # Add some "land" points
    mask[:, 10:15, 15:20] = False

    # Wind fields: [B, Nlon, Nlat]
    wind_u = rng.randn(B, Nlon, Nlat).astype(np.float32) * 5.0
    wind_v = rng.randn(B, Nlon, Nlat).astype(np.float32) * 5.0

    # Depth: positive for sea, 0 for land (consistent with mask)
    # [B, Nlon, Nlat]
    depth = np.abs(rng.randn(B, Nlon, Nlat).astype(np.float32)) * 100.0 + 10.0
    depth[~mask] = 0.0  # land points have depth = 0

    # Coordinate arrays (evenly spaced)
    lon = np.linspace(100.0, 122.0, Nlon, dtype=np.float32)   # degrees
    lat = np.linspace(10.0, 28.0, Nlat, dtype=np.float32)     # degrees
    theta = np.linspace(0, 2 * np.pi * (1 - 1.0 / D), D, dtype=np.float32)
    # Standard WW3 frequency discretization (geometric progression)
    freq_start = 0.0345
    freq_ratio = 1.1
    freq = np.array(
        [freq_start * freq_ratio**i for i in range(F)],
        dtype=np.float32
    )

    return {
        "spectra": spectra,
        "boundary_condition": boundary_condition,
        "mask": mask,
        "wind_u": wind_u,
        "wind_v": wind_v,
        "depth": depth,
        "lon": lon,
        "lat": lat,
        "theta": theta,
        "freq": freq,
    }


def build_model_from_config(config_path: str, device: torch.device):
    """Build a ModelArchitecture from a gin config.

    Returns (model, config_name).
    """
    gin.clear_config()
    gin.parse_config_file(os.path.join(PROJECT_ROOT, config_path))
    model = architecture.ModelArchitecture()
    model = model.to(device)
    return model


def numpy_to_torch(np_dict: dict, device: torch.device) -> dict:
    """Convert numpy dict values to torch tensors on device."""
    return {k: torch.from_numpy(v).to(device) for k, v in np_dict.items()}


def generate_baseline_for_config(config_path: str, inputs_np: dict, device: torch.device):
    """Run forward pass for one config and extract all intermediate states.

    Returns dict of numpy arrays to save.
    """
    config_name = config_short_name(config_path)
    print(f"\n{'='*60}")
    print(f"Generating baseline for: {config_name}")
    print(f"Config: {config_path}")
    print(f"{'='*60}")

    # Set random seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Build model
    model = build_model_from_config(config_path, device)

    # Set wave environment
    lon_t = torch.from_numpy(inputs_np["lon"]).to(device)
    lat_t = torch.from_numpy(inputs_np["lat"]).to(device)
    theta_t = torch.from_numpy(inputs_np["theta"]).to(device)
    freq_t = torch.from_numpy(inputs_np["freq"]).to(device)
    model.set_wave_environment(lon_t, lat_t, theta_t, freq_t)

    # Prepare inputs
    spectra = torch.from_numpy(inputs_np["spectra"]).to(device)
    boundary_condition = torch.from_numpy(inputs_np["boundary_condition"]).to(device)
    mask = torch.from_numpy(inputs_np["mask"]).to(device)
    depth = torch.from_numpy(inputs_np["depth"]).to(device)
    wind_u = torch.from_numpy(inputs_np["wind_u"]).to(device)
    wind_v = torch.from_numpy(inputs_np["wind_v"]).to(device)

    environments = {
        "depth": depth,
        "wind_u": wind_u,
        "wind_v": wind_v,
        "bathymetry": depth.unsqueeze(-1).unsqueeze(-1),  # [B, Nlon, Nlat, 1, 1] for embeddings
    }

    # ------- Capture intermediate states -------
    print("1. Computing wavenumbers...")
    freq_meta = model.metadata.get("freq")
    depth_5d = depth.unsqueeze(-1).unsqueeze(-1)
    wavenum = model.wavenum_solver(
        freq=freq_meta, depth=depth_5d, metadata=model.metadata
    )
    print(f"   wavenum shape: {wavenum.shape}, range: [{wavenum.min():.6f}, {wavenum.max():.6f}]")

    print("2. Computing group velocity...")
    group_velocity = model.group_velocity_calculator(
        freq=freq_meta, wavenum=wavenum, depth=depth_5d
    )
    print(f"   Cg shape: {group_velocity.shape}, range: [{group_velocity.min():.6f}, {group_velocity.max():.6f}]")

    print("3. Computing encoder output...")
    enhanced_spectra = model.encoder(
        spectra=spectra, environdata=environments, mask=mask
    )

    print("4. Computing parameterization (stot)...")
    physics_metadata = model.metadata.copy()
    physics_metadata.update({"wavenum": wavenum, "Cg": group_velocity})
    stot = model.parameterization(
        spectra=enhanced_spectra,
        environdata=environments,
        metadata=physics_metadata,
        mask=mask,
    )
    print(f"   stot shape: {stot.shape}, range: [{stot.min():.6f}, {stot.max():.6f}]")

    print("5. Running full forward pass...")
    with torch.no_grad():
        output_spectra = model(
            spectra=spectra,
            environments=environments,
            mask=mask,
            boundary_condition=boundary_condition,
        )
    print(f"   output shape: {output_spectra.shape}, range: [{output_spectra.min():.6f}, {output_spectra.max():.6f}]")

    # Capture metadata tensors
    metadata_tensors = {}
    for key, val in model.metadata.items():
        if isinstance(val, torch.Tensor):
            metadata_tensors[f"metadata_{key}"] = val.detach().cpu().numpy()

    # Collect model parameter count info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Model params: {total_params} total, {trainable_params} trainable")

    # ------- Assemble baseline dict -------
    baseline = {
        # Inputs
        "spectra_input": inputs_np["spectra"],
        "boundary_condition": inputs_np["boundary_condition"],
        "mask": inputs_np["mask"],
        "wind_u": inputs_np["wind_u"],
        "wind_v": inputs_np["wind_v"],
        "depth": inputs_np["depth"],
        "lon": inputs_np["lon"],
        "lat": inputs_np["lat"],
        "theta": inputs_np["theta"],
        "freq": inputs_np["freq"],
        # Intermediate states
        "wavenum": wavenum.detach().cpu().numpy(),
        "group_velocity": group_velocity.detach().cpu().numpy(),
        "stot": stot.detach().cpu().numpy(),
        "enhanced_spectra": enhanced_spectra.detach().cpu().numpy(),
        # Output
        "output_spectra": output_spectra.detach().cpu().numpy(),
        # Model info
        "total_params": np.array(total_params),
        "trainable_params": np.array(trainable_params),
    }
    # Add metadata tensors
    baseline.update(metadata_tensors)

    return baseline


def verify_baseline_reproducibility(config_path: str, inputs_np: dict, baseline: dict, device: torch.device):
    """Re-run the forward pass and verify exact match with saved baseline.

    This implements the T0 test from the Plan.
    """
    config_name = config_short_name(config_path)
    print(f"\nVerifying reproducibility for {config_name}...")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = build_model_from_config(config_path, device)

    lon_t = torch.from_numpy(inputs_np["lon"]).to(device)
    lat_t = torch.from_numpy(inputs_np["lat"]).to(device)
    theta_t = torch.from_numpy(inputs_np["theta"]).to(device)
    freq_t = torch.from_numpy(inputs_np["freq"]).to(device)
    model.set_wave_environment(lon_t, lat_t, theta_t, freq_t)

    spectra = torch.from_numpy(inputs_np["spectra"]).to(device)
    boundary_condition = torch.from_numpy(inputs_np["boundary_condition"]).to(device)
    mask = torch.from_numpy(inputs_np["mask"]).to(device)
    depth = torch.from_numpy(inputs_np["depth"]).to(device)
    wind_u = torch.from_numpy(inputs_np["wind_u"]).to(device)
    wind_v = torch.from_numpy(inputs_np["wind_v"]).to(device)

    environments = {"depth": depth, "wind_u": wind_u, "wind_v": wind_v,
                     "bathymetry": depth.unsqueeze(-1).unsqueeze(-1)}

    with torch.no_grad():
        output_2 = model(
            spectra=spectra,
            environments=environments,
            mask=mask,
            boundary_condition=boundary_condition,
        )

    output_2_np = output_2.detach().cpu().numpy()
    np.testing.assert_array_equal(
        baseline["output_spectra"],
        output_2_np,
        err_msg=f"Reproducibility check FAILED for {config_name}!",
    )
    print(f"  PASSED: output is bitwise identical on re-run.")


def main():
    os.makedirs(FIXTURES_DIR, exist_ok=True)
    device = torch.device("cpu")  # Use CPU for deterministic baseline

    print("=" * 60)
    print("NeuralWave JAX - PyTorch Baseline Generator")
    print(f"Device: {device}")
    print(f"Output dir: {FIXTURES_DIR}")
    print(f"Grid: B={B}, Nlon={Nlon}, Nlat={Nlat}, D={D}, F={F}")
    print("=" * 60)

    # Generate fixed inputs (shared across all configs)
    inputs_np = generate_fixed_inputs(SEED)

    # Save the shared inputs separately
    inputs_path = os.path.join(FIXTURES_DIR, "shared_inputs.npz")
    np.savez_compressed(inputs_path, **inputs_np)
    print(f"\nSaved shared inputs to {inputs_path}")

    # Process each standard configuration
    results_summary = {}
    for config_path in STANDARD_CONFIGS:
        config_name = config_short_name(config_path)
        try:
            baseline = generate_baseline_for_config(config_path, inputs_np, device)

            # Save baseline
            baseline_path = os.path.join(FIXTURES_DIR, f"{config_name}_baseline.npz")
            np.savez_compressed(baseline_path, **baseline)
            print(f"\nSaved baseline to {baseline_path}")
            print(f"  File size: {os.path.getsize(baseline_path) / 1024:.1f} KB")

            # Verify reproducibility (T0 test)
            verify_baseline_reproducibility(config_path, inputs_np, baseline, device)

            results_summary[config_name] = {
                "status": "PASSED",
                "output_shape": list(baseline["output_spectra"].shape),
                "output_range": [
                    float(baseline["output_spectra"].min()),
                    float(baseline["output_spectra"].max()),
                ],
                "wavenum_range": [
                    float(baseline["wavenum"].min()),
                    float(baseline["wavenum"].max()),
                ],
                "Cg_range": [
                    float(baseline["group_velocity"].min()),
                    float(baseline["group_velocity"].max()),
                ],
                "total_params": int(baseline["total_params"]),
                "trainable_params": int(baseline["trainable_params"]),
            }
        except Exception as e:
            print(f"\nERROR generating baseline for {config_name}: {e}")
            import traceback
            traceback.print_exc()
            results_summary[config_name] = {"status": "FAILED", "error": str(e)}

    # Save summary
    summary_path = os.path.join(FIXTURES_DIR, "baseline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"\n{'='*60}")
    print(f"Summary saved to {summary_path}")

    # Print final summary table
    print(f"\n{'='*60}")
    print("BASELINE GENERATION SUMMARY")
    print(f"{'='*60}")
    all_passed = True
    for name, info in results_summary.items():
        status = info["status"]
        marker = "PASS" if status == "PASSED" else "FAIL"
        print(f"  [{marker}] {name}")
        if status == "PASSED":
            print(f"         params: {info['total_params']} (trainable: {info['trainable_params']})")
            print(f"         output range: [{info['output_range'][0]:.6f}, {info['output_range'][1]:.6f}]")
        else:
            print(f"         error: {info.get('error', 'unknown')}")
            all_passed = False

    if all_passed:
        print(f"\nAll {len(STANDARD_CONFIGS)} configurations PASSED.")
    else:
        print(f"\nSome configurations FAILED. Check errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
