# -*- coding: utf-8 -*-
"""
Physics calculations for NeuralWave JAX.

JAX equivalent of waden_hpc/physics_calculation.py.
All calculations are implemented as pure functions (no nn.Module).
Functions are JIT-compatible and support automatic differentiation.

Mapping:
    WaveNumSolver              -> solve_wavenumber
    GroupVelocityCalculator    -> compute_group_velocity
    calculate_depth_dispersion_derivative  -> (same name)
"""

import jax
import jax.numpy as jnp
import gin


@gin.configurable
def solve_wavenumber(freq, depth, gravity=9.806, max_iter=50, tol=1e-6, metadata=None):
    """
    Solve the dispersion relation via binary search (bisection method).

    Dispersion relation:  tanh(k*d) = omega^2 * d / (g * k*d)

    JAX equivalent of waden_hpc.physics_calculation.WaveNumSolver.
    Uses jax.lax.fori_loop for fixed-iteration bisection (JIT-friendly).
    The PyTorch version runs all max_iter iterations without early stopping
    (convergence check was disabled for torch.compile compatibility),
    so we use fori_loop (fixed count) rather than while_loop.

    Parameters
    ----------
    freq : jax.Array
        Wave frequency (Hz). Shape: [F] or broadcastable.
    depth : jax.Array
        Water depth (m). Shape: [B, H, W, 1, 1].
    gravity : float
        Gravitational acceleration (m/s^2).
    max_iter : int
        Number of bisection iterations.
    tol : float
        Convergence tolerance (reserved; not used for early stopping).

    Returns
    -------
    jax.Array
        Wave number (rad/m). Shape: [B, H, W, 1, F].
    """
    if metadata is not None:
        gravity = metadata.get("gravity", gravity)

    omega = 2 * jnp.pi * freq
    # depth: [B, H, W, 1, 1] -> [B, H, W, 1, 1, 1]
    depth_ext = jnp.expand_dims(depth, axis=-1)

    # Pre-broadcast k bounds to full output shape [B, H, W, 1, 1, F]
    broadcast_target = omega * depth_ext
    k_lower = jnp.full_like(broadcast_target, 1e-4)
    k_upper = jnp.full_like(broadcast_target, 10.0)

    def body_fn(i, state):
        k_low, k_high = state
        k_mid = (k_low + k_high) / 2
        kh_mid = k_mid * depth_ext
        f_mid = jnp.tanh(kh_mid) - (omega**2 * depth_ext) / (gravity * kh_mid)
        # f_mid > 0 means k is too large -> lower the upper bound
        k_high = jnp.where(f_mid > 0, k_mid, k_high)
        k_low = jnp.where(f_mid <= 0, k_mid, k_low)
        return k_low, k_high

    k_lower, k_upper = jax.lax.fori_loop(0, max_iter, body_fn, (k_lower, k_upper))

    k = (k_lower + k_upper) / 2

    # Close boundary for land areas (NaN -> 0)
    k = jnp.where(jnp.isnan(k), 0.0, k)
    # Round to 5 decimal places (matches PyTorch baseline precision)
    k = jnp.round(k, 5)
    # Remove the extra depth dimension: [B,H,W,1,1,F] -> [B,H,W,1,F]
    return jnp.squeeze(k, axis=-2)


@gin.configurable
def compute_group_velocity(freq, wavenum, depth, method='standard'):
    """
    Calculate group velocity of the wave field.

    Cg = n * (sigma / k)
    where n = 0.5 + k*d / sinh(2*k*d),  sigma = 2*pi*f

    See WW3 manual v5.16, Page 12, Equation (2.6).
    JAX equivalent of waden_hpc.physics_calculation.GroupVelocityCalculator.

    Parameters
    ----------
    freq : jax.Array
        Wave frequency (Hz). Shape: [F] or broadcastable.
    wavenum : jax.Array
        Wave number (rad/m). Shape: [B, H, W, 1, F].
    depth : jax.Array
        Water depth (m). Shape: [B, H, W, 1, 1].
    method : str
        Calculation method (reserved for future use).

    Returns
    -------
    jax.Array
        Group velocity (m/s). Same shape as wavenum.
    """
    sigma = 2 * jnp.pi * freq

    # Avoid division by zero for zero wavenumber (land points)
    safe_wavenum = jnp.clip(wavenum, min=1e-8)

    # sinh(2kd) can overflow for deep water or be 0 for land
    sinh_term = jnp.sinh(2 * wavenum * depth)
    safe_sinh_term = jnp.clip(sinh_term, min=1e-8)

    n = 0.5 + (wavenum * depth) / safe_sinh_term
    Cg = n * (sigma / safe_wavenum)

    # Zero out land points where wavenum is essentially zero
    Cg = jnp.where(wavenum > 1e-7, Cg, 0.0)

    return Cg


@gin.configurable
def calculate_depth_dispersion_derivative(Cg, wavenum, freq, depth, eps=1e-9):
    """
    Calculate the depth dispersion derivative (DsDd).

    DsDd = (Cg * k - 0.5 * f * 2*pi) / depth
    Set to 0 where k*d >= 5 (deep water limit) and clamped to non-negative.

    Used in theta/k tendency calculations for depth refraction.
    JAX equivalent of waden_hpc.physics_calculation.calculate_depth_dispersion_derivative.

    Parameters
    ----------
    Cg : jax.Array
        Group velocity.
    wavenum : jax.Array
        Wave number.
    freq : jax.Array
        Wave frequency (Hz).
    depth : jax.Array
        Water depth (m).
    eps : float
        Small value to avoid division by zero.

    Returns
    -------
    jax.Array
        Depth dispersion derivative. Non-negative, zero in deep water.
    """
    # Deep water mask: k*d >= 5 means deep water (no bottom effect)
    mk_dsdd = depth * wavenum >= 5

    safe_depth = jnp.clip(depth, min=eps)
    DsDd = (Cg * wavenum - 0.5 * freq * 2 * jnp.pi) / safe_depth

    # Clean up numerical artifacts
    DsDd = jnp.nan_to_num(DsDd, nan=0.0, posinf=0.0, neginf=0.0)
    # Zero out deep water points
    DsDd = jnp.where(mk_dsdd, 0.0, DsDd)
    # Physical constraint: DsDd must be non-negative
    DsDd = jnp.clip(DsDd, min=0.0)

    return DsDd
