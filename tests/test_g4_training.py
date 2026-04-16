# -*- coding: utf-8 -*-
"""Gate 4 training consistency tests for NeuralWave JAX."""

from __future__ import annotations

import os
import sys

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pytest
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuralwave_jax.architecture import build_standard_jax_model, convert_torch_model_to_jax
from tests.test_g3_architecture import _build_torch_model
from training.jax_bridge import stage_batch
from training.jax_training import compute_loss, create_optimizer, eval_epoch, extract_host_param_values, restore_checkpoint, save_checkpoint, train_model, train_step


CONFIG_NAME = "model_mlpParam_c5_sdnEmb2_NNTend"
TRAIN_LR = 5e-5
WEIGHT_DECAY = 1e-5
BETAS = (0.9, 0.99)
GRID_SHAPE = (4, 3)
SPEC_SHAPE = (24, 30)


def _wave_environment():
    lon = np.linspace(0, 3, GRID_SHAPE[0], dtype=np.float32)
    lat = np.linspace(-1, 1, GRID_SHAPE[1], dtype=np.float32)
    theta = np.linspace(0.0, 2 * np.pi, SPEC_SHAPE[0], endpoint=False, dtype=np.float32)
    freq = np.geomspace(0.05, 0.5, SPEC_SHAPE[1]).astype(np.float32)
    return lon, lat, theta, freq


def _set_wave_environment(torch_model, jax_model):
    lon, lat, theta, freq = _wave_environment()
    torch_model.set_wave_environment(
        torch.from_numpy(lon),
        torch.from_numpy(lat),
        torch.from_numpy(theta),
        torch.from_numpy(freq),
    )
    jax_model.set_wave_environment(lon, lat, theta, freq)


def _make_synced_models(config_name: str = CONFIG_NAME):
    torch.manual_seed(0)
    jax_model = build_standard_jax_model(config_name, rng_seed=0)
    torch_model = _build_torch_model(config_name)
    _set_wave_environment(torch_model, jax_model)
    convert_torch_model_to_jax(torch_model, jax_model)
    return torch_model, jax_model


def _make_batch(seed: int):
    rs = np.random.RandomState(seed)
    batch_size = 1
    lead_time = 1
    nlon, nlat = GRID_SHAPE
    ntheta, nfreq = SPEC_SHAPE
    spec_ini = rs.randn(batch_size, 1, nlon, nlat, ntheta, nfreq).astype(np.float32) * 1e-3
    forcings = rs.randn(batch_size, lead_time, nlon, nlat, 3).astype(np.float32)
    bathy = np.abs(rs.randn(batch_size, lead_time, nlon, nlat, 1).astype(np.float32)) + 10.0
    targets = rs.randn(batch_size, lead_time, nlon, nlat, ntheta, nfreq).astype(np.float32) * 1e-3
    mask = np.ones((batch_size, 1, nlon, nlat, 1), dtype=bool)
    sparse_mask = np.ones((batch_size, 1, nlon, nlat, 1), dtype=bool)
    return spec_ini, forcings, bathy, targets, mask, sparse_mask


def _torch_rollout_loss(model, batch) -> torch.Tensor:
    spec_ini, forcings, bathy, targets, mask, sparse_mask = batch
    spec_ini_t = torch.from_numpy(spec_ini).float()
    forcings_t = torch.from_numpy(forcings).float()
    bathy_t = torch.from_numpy(bathy).float()
    targets_t = torch.from_numpy(targets).float()
    mask_t = torch.from_numpy(mask).bool()
    sparse_t = torch.from_numpy(sparse_mask).bool()

    spectra_next = torch.nan_to_num(spec_ini_t).squeeze(1)
    targets_t = torch.nan_to_num(targets_t)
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

    predictions = torch.stack(rollout, dim=1)
    loss_mask = sparse_t.squeeze(-1).squeeze(1).unsqueeze(-1).unsqueeze(-1).float()
    return ((predictions - targets_t) ** 2 * loss_mask).sum() / max(
        float(loss_mask.sum().item()) * SPEC_SHAPE[0] * SPEC_SHAPE[1],
        1.0,
    )


def _torch_train_step(model, optimizer, batch):
    optimizer.zero_grad()
    loss = _torch_rollout_loss(model, batch)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    return float(loss.item()), float(grad_norm.item())


def _leaf_max_abs_diff(tree_a, tree_b) -> float:
    leaves_a = jtu.tree_leaves(tree_a)
    leaves_b = jtu.tree_leaves(tree_b)
    return max(float(np.max(np.abs(a - b))) for a, b in zip(leaves_a, leaves_b))


@pytest.mark.consistency
def test_single_training_step_consistency():
    torch_model, jax_model = _make_synced_models()
    optimizer_torch = torch.optim.AdamW(torch_model.parameters(), lr=TRAIN_LR, weight_decay=WEIGHT_DECAY, betas=BETAS)
    optimizer_jax, _ = create_optimizer(
        jax_model,
        learning_rate=TRAIN_LR,
        weight_decay=WEIGHT_DECAY,
        beta1=BETAS[0],
        beta2=BETAS[1],
        max_grad_norm=1.0,
        step_size=20,
        gamma=0.5,
        steps_per_epoch=1,
    )
    batch = _make_batch(seed=0)

    torch_loss, torch_grad_norm = _torch_train_step(torch_model, optimizer_torch, batch)
    jax_metrics = train_step(jax_model, optimizer_jax, stage_batch(batch))

    converted_after = build_standard_jax_model(CONFIG_NAME, rng_seed=0)
    converted_after_torch = _build_torch_model(CONFIG_NAME)
    _set_wave_environment(converted_after_torch, converted_after)
    convert_torch_model_to_jax(torch_model, converted_after)

    np.testing.assert_allclose(float(jax_metrics["loss"]), torch_loss, atol=1e-4, rtol=1e-3)
    np.testing.assert_allclose(float(jax_metrics["grad_norm"]), torch_grad_norm, atol=1e-3, rtol=1e-3)
    assert _leaf_max_abs_diff(extract_host_param_values(jax_model), extract_host_param_values(converted_after)) < 1e-4


@pytest.mark.consistency
def test_multi_epoch_training_convergence():
    torch_model, jax_model = _make_synced_models()
    optimizer_torch = torch.optim.AdamW(torch_model.parameters(), lr=TRAIN_LR, weight_decay=WEIGHT_DECAY, betas=BETAS)
    optimizer_jax, _ = create_optimizer(
        jax_model,
        learning_rate=TRAIN_LR,
        weight_decay=WEIGHT_DECAY,
        beta1=BETAS[0],
        beta2=BETAS[1],
        max_grad_norm=1.0,
        step_size=20,
        gamma=0.5,
        steps_per_epoch=2,
    )
    batches = [_make_batch(seed=0), _make_batch(seed=1)]

    torch_losses = []
    jax_losses = []
    for _ in range(5):
        torch_total = 0.0
        jax_total = 0.0
        for batch in batches:
            torch_total += _torch_train_step(torch_model, optimizer_torch, batch)[0]
            jax_total += float(train_step(jax_model, optimizer_jax, stage_batch(batch))["loss"])
        torch_losses.append(torch_total / len(batches))
        jax_losses.append(jax_total / len(batches))

    assert abs(jax_losses[-1] - torch_losses[-1]) / torch_losses[-1] < 0.05


@pytest.mark.consistency
def test_checkpoint_save_restore_roundtrip(tmp_path):
    _torch_model, jax_model = _make_synced_models(config_name="model_unetParam_c5")
    optimizer_jax, _ = create_optimizer(
        jax_model,
        learning_rate=TRAIN_LR,
        weight_decay=WEIGHT_DECAY,
        beta1=BETAS[0],
        beta2=BETAS[1],
        max_grad_norm=1.0,
        step_size=20,
        gamma=0.5,
        steps_per_epoch=1,
    )

    original = extract_host_param_values(jax_model)
    checkpoint_dir = tmp_path / "g4_ckpt"
    save_checkpoint(jax_model, optimizer_jax, checkpoint_dir)
    jax_model.parameterization.unet.outc.conv.bias.value = jax_model.parameterization.unet.outc.conv.bias.value + 1.0
    restore_checkpoint(jax_model, optimizer_jax, checkpoint_dir)
    restored = extract_host_param_values(jax_model)

    assert _leaf_max_abs_diff(original, restored) == 0.0


@pytest.mark.consistency
@pytest.mark.jit
def test_batch_staging_boundary_outputs_jax_arrays():
    _torch_model, jax_model = _make_synced_models()
    optimizer_jax, _ = create_optimizer(
        jax_model,
        learning_rate=TRAIN_LR,
        weight_decay=WEIGHT_DECAY,
        beta1=BETAS[0],
        beta2=BETAS[1],
        max_grad_norm=1.0,
        step_size=20,
        gamma=0.5,
        steps_per_epoch=1,
    )
    numpy_batch = _make_batch(seed=2)
    torch_batch = tuple(torch.from_numpy(item) for item in numpy_batch)
    staged_batch = stage_batch(torch_batch)

    for leaf in jtu.tree_leaves(staged_batch):
        assert isinstance(leaf, jax.Array)

    metrics = train_step(jax_model, optimizer_jax, staged_batch)
    assert float(metrics["loss"]) >= 0.0


@pytest.mark.consistency
def test_step_lr_schedule_decays_every_boundary():
    _torch_model, jax_model = _make_synced_models()
    _optimizer_jax, schedule = create_optimizer(
        jax_model,
        learning_rate=1.0,
        weight_decay=WEIGHT_DECAY,
        beta1=BETAS[0],
        beta2=BETAS[1],
        max_grad_norm=1.0,
        step_size=20,
        gamma=0.5,
        steps_per_epoch=2,
    )

    np.testing.assert_allclose(float(schedule(0)), 1.0)
    np.testing.assert_allclose(float(schedule(39)), 1.0)
    np.testing.assert_allclose(float(schedule(40)), 0.5)
    np.testing.assert_allclose(float(schedule(79)), 0.5)
    np.testing.assert_allclose(float(schedule(80)), 0.25)


@pytest.mark.consistency
def test_train_model_uses_spec_norm_only_for_training_loss(tmp_path):
    _torch_model, jax_model = _make_synced_models()
    optimizer_jax, schedule = create_optimizer(
        jax_model,
        learning_rate=TRAIN_LR,
        weight_decay=WEIGHT_DECAY,
        beta1=BETAS[0],
        beta2=BETAS[1],
        max_grad_norm=1.0,
        step_size=20,
        gamma=0.5,
        steps_per_epoch=1,
    )
    batch = stage_batch(_make_batch(seed=3))
    spec_norm = {
        "mean": jnp.linspace(0.01, 0.3, SPEC_SHAPE[1], dtype=jnp.float32),
        "std": jnp.linspace(0.5, 1.5, SPEC_SHAPE[1], dtype=jnp.float32),
    }

    expected_train_loss = float(compute_loss(jax_model, batch, spec_norm=spec_norm)[0])
    expected_val_loss = eval_epoch([batch], jax_model, spec_norm=None)["loss"]
    normalized_val_loss = eval_epoch([batch], jax_model, spec_norm=spec_norm)["loss"]

    history = train_model(
        train_batches=[batch],
        val_batches=[batch],
        model=jax_model,
        optimizer=optimizer_jax,
        schedule=schedule,
        epochs=1,
        checkpoint_dir=tmp_path / "best_checkpoint",
        spec_norm=spec_norm,
    )

    np.testing.assert_allclose(history["train_loss"][0], expected_train_loss, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(history["val_loss"][0], expected_val_loss, atol=1e-4, rtol=1e-4)
    assert not np.isclose(history["val_loss"][0], normalized_val_loss)