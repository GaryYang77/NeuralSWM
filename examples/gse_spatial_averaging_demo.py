#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone reproduction of Tolman (2002) GSE spatial averaging.

This file is intentionally independent from waden_hpc.ModelAdvance.  It is a
small, executable laboratory for the Section 2 / Appendix A "fractional-step"
spatial averaging method:

    normal propagation step -> local spatial averaging step

The tensor layout matches NeuralWave/WADEN:

    N:     [B, H, W, D, F]
    depth: [B, H, W, 1, 1]
    Cg:    [B, H, W, D, F]

Here H is the x/lon-like dimension and W is the y/lat-like dimension.  The
direction convention follows the current NeuralWave propagation code:

    cx = Cg * sin(theta)
    cy = Cg * cos(theta)

That differs from Appendix A's mathematical angle convention, where
cx = Cg * cos(theta) and cy = Cg * sin(theta).  The formulas below are the same
geometry rewritten for NeuralWave's theta convention.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/neuralwave_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/neuralwave_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
os.makedirs(os.environ["XDG_CACHE_HOME"], exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


TensorDict = Dict[str, torch.Tensor]


@dataclass
class DemoState:
    """All synthetic fields needed by the demo and plots."""

    N: torch.Tensor
    Cg: torch.Tensor
    depth: torch.Tensor
    land_mask: torch.Tensor
    metadata: TensorDict
    x_km: torch.Tensor
    y_km: torch.Tensor
    source_x_km: float
    source_y_km: float
    initial_sigma_km: float
    selected_direction_index: int
    selected_frequency_index: int


def _as_tensor(value: torch.Tensor | float, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=ref.device, dtype=ref.dtype)
    return torch.tensor(value, device=ref.device, dtype=ref.dtype)


def _angle_difference(a: torch.Tensor, b: float | torch.Tensor) -> torch.Tensor:
    """Smallest signed angular difference in radians."""

    return torch.atan2(torch.sin(a - b), torch.cos(a - b))


def log_frequency_widths(freq: torch.Tensor, ratio: float) -> torch.Tensor:
    """Cell widths for logarithmic frequency centers f[i+1] = ratio * f[i]."""

    half_ratio = math.sqrt(ratio)
    return freq * (half_ratio - 1.0 / half_ratio)


def solve_wavenumber_binary(
    freq: torch.Tensor,
    depth: torch.Tensor,
    gravity: float = 9.80665,
    iterations: int = 64,
) -> torch.Tensor:
    """Solve omega^2 = g k tanh(k depth) with a robust binary search."""

    freq_5d = freq.view(1, 1, 1, 1, -1)
    omega = 2.0 * math.pi * freq_5d
    safe_depth = torch.clamp(depth, min=0.05)

    k_low = torch.full_like(omega * safe_depth, 1e-8)
    k_high = torch.full_like(k_low, 10.0)

    for _ in range(iterations):
        k_mid = 0.5 * (k_low + k_high)
        residual = gravity * k_mid * torch.tanh(k_mid * safe_depth) - omega**2
        k_high = torch.where(residual > 0.0, k_mid, k_high)
        k_low = torch.where(residual <= 0.0, k_mid, k_low)

    return 0.5 * (k_low + k_high)


def group_velocity_from_wavenumber(
    freq: torch.Tensor,
    wavenum: torch.Tensor,
    depth: torch.Tensor,
    gravity: float = 9.80665,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Finite-depth group velocity used by the synthetic NeuralWave-like state."""

    del gravity  # The dispersion relation has already used g in k.
    freq_5d = freq.view(1, 1, 1, 1, -1)
    sigma = 2.0 * math.pi * freq_5d
    kh = wavenum * depth

    # For large kh, kh / sinh(2kh) is effectively zero.  Clamping avoids infs.
    sinh_term = torch.sinh(torch.clamp(2.0 * kh, max=50.0))
    n_factor = 0.5 + kh / torch.clamp(sinh_term, min=eps)
    Cg = n_factor * sigma / torch.clamp(wavenum, min=eps)
    return torch.where((depth > 0.0) & (wavenum > eps), Cg, torch.zeros_like(Cg))


def build_demo_state(
    batch: int = 1,
    nx: int = 45,
    ny: int = 37,
    ndir: int = 24,
    nfreq: int = 12,
    dx_m: float = 100_000.0,
    dy_m: float = 100_000.0,
    freq0: float = 0.03453,
    freq_ratio: float = 1.1,
    include_land: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 7,
) -> DemoState:
    """Create a compact GSE-like swell field with variable depth and Cg."""

    torch.manual_seed(seed)
    device = torch.device(device)
    dtype = torch.float32

    x_km = torch.arange(nx, device=device, dtype=dtype) * (dx_m / 1000.0)
    y_km = torch.arange(ny, device=device, dtype=dtype) * (dy_m / 1000.0)
    x2, y2 = torch.meshgrid(x_km, y_km, indexing="ij")

    # A smooth shelf-like bathymetry plus a weak undulation, in meters.
    shelf = 1.0 / (1.0 + torch.exp(-(x2 - 3300.0) / 350.0))
    depth_2d = 4300.0 - 2600.0 * shelf + 250.0 * torch.sin(y2 / 650.0)
    depth_2d = torch.clamp(depth_2d, min=30.0, max=5000.0)

    if include_land:
        island = ((x2 - 3500.0) / 420.0) ** 2 + ((y2 - 1000.0) / 520.0) ** 2 < 1.0
        coast = (x2 > 4100.0) & (y2 < 1700.0)
        land_mask_2d = ~(island | coast)
    else:
        land_mask_2d = torch.ones_like(depth_2d, dtype=torch.bool)

    depth_2d = torch.where(land_mask_2d, depth_2d, torch.zeros_like(depth_2d))
    depth = depth_2d.unsqueeze(0).repeat(batch, 1, 1).unsqueeze(-1).unsqueeze(-1)
    land_mask = land_mask_2d.unsqueeze(0).repeat(batch, 1, 1)

    theta = torch.arange(ndir, device=device, dtype=dtype) * (2.0 * math.pi / ndir)
    freq = freq0 * freq_ratio ** torch.arange(nfreq, device=device, dtype=dtype)
    dfreq = log_frequency_widths(freq, freq_ratio)

    wavenum = solve_wavenumber_binary(freq, depth)
    Cg_base = group_velocity_from_wavenumber(freq, wavenum, depth)
    Cg = Cg_base.expand(batch, nx, ny, ndir, nfreq).contiguous()
    Cg = torch.where(land_mask.unsqueeze(-1).unsqueeze(-1), Cg, torch.zeros_like(Cg))

    source_x_km = 500.0
    source_y_km = 450.0
    mean_theta = math.radians(45.0)  # NeuralWave convention: 0 north, pi/2 east.
    theta_sigma = math.radians(20.0)
    peak_freq = 0.085
    freq_sigma = 0.012
    initial_sigma_km = 150.0

    spatial_packet = torch.exp(
        -0.5 * ((x2 - source_x_km) ** 2 + (y2 - source_y_km) ** 2) / (initial_sigma_km**2)
    )
    N = torch.zeros((batch, nx, ny, ndir, nfreq), device=device, dtype=dtype)
    for d in range(ndir):
        dtheta = _angle_difference(theta[d], mean_theta)
        dir_weight = torch.exp(-0.5 * (dtheta / theta_sigma) ** 2)
        if dir_weight < 1e-4:
            continue
        for f in range(nfreq):
            freq_weight = torch.exp(-0.5 * ((freq[f] - peak_freq) / freq_sigma) ** 2)
            amp = dir_weight * freq_weight
            if amp < 1e-5:
                continue
            packet = amp * spatial_packet
            N[:, :, :, d, f] = packet.unsqueeze(0)

    N = torch.where(land_mask.unsqueeze(-1).unsqueeze(-1), N, torch.zeros_like(N))

    Dlon = torch.full((1, nx, ny, 1, 1), dx_m, device=device, dtype=dtype)
    Dlat = torch.full((1, nx, ny, 1, 1), dy_m, device=device, dtype=dtype)
    metadata = {
        "theta": theta.view(1, 1, 1, ndir, 1),
        "freq": freq.view(1, 1, 1, 1, nfreq),
        "DFreq": dfreq.view(1, 1, 1, 1, nfreq),
        "DTH": torch.tensor(2.0 * math.pi / ndir, device=device, dtype=dtype),
        "Dlon": Dlon,
        "Dlat": Dlat,
        "freq_ratio": torch.tensor(freq_ratio, device=device, dtype=dtype),
    }

    selected_direction_index = int(torch.argmin(torch.abs(_angle_difference(theta, mean_theta))).item())
    selected_frequency_index = int(torch.argmin(torch.abs(freq - peak_freq)).item())

    return DemoState(
        N=N,
        Cg=Cg,
        depth=depth,
        land_mask=land_mask,
        metadata=metadata,
        x_km=x_km,
        y_km=y_km,
        source_x_km=source_x_km,
        source_y_km=source_y_km,
        initial_sigma_km=initial_sigma_km,
        selected_direction_index=selected_direction_index,
        selected_frequency_index=selected_frequency_index,
    )


def _add_constant_offset(
    weights: torch.Tensor,
    offset_x: int,
    offset_y: int,
    value: torch.Tensor,
) -> None:
    weights[..., offset_x + 1, offset_y + 1] = weights[..., offset_x + 1, offset_y + 1] + value


def compute_gse_average_weights(
    Cg: torch.Tensor,
    metadata: TensorDict,
    alpha_s: float,
    alpha_n: float,
    dt: float,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute Appendix-A nine-point averaging weights for every source cell.

    Returns:
        weights with shape [B, H, W, D, F, 3, 3].  The last two axes are offsets
        [-1, 0, 1] in x and y.  Each source cell distributes its energy with
        weights.sum((-1, -2)) == 1 before land/boundary masking.
    """

    if Cg.ndim != 5:
        raise ValueError(f"Cg must have shape [B, H, W, D, F], got {tuple(Cg.shape)}")

    theta = _as_tensor(metadata["theta"], Cg)
    dtheta = _as_tensor(metadata["DTH"], Cg)
    dx = torch.clamp(_as_tensor(metadata["Dlon"], Cg), min=eps)
    dy = torch.clamp(_as_tensor(metadata["Dlat"], Cg), min=eps)
    freq_ratio = float(_as_tensor(metadata["freq_ratio"], Cg).detach().cpu().item())

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)

    # Appendix A, rewritten for NeuralWave's direction convention:
    #   streamwise e_s = (sin(theta), cos(theta))
    #   normal     e_n = (-cos(theta), sin(theta))
    # 参考公式 15：如果一个谱格点代表中心两侧各半个格距，那么理论上需要覆盖的范围应当约为 +/- 0.5 个格距。这里的 0.5 就是那个半个格距的概念。
    # 这里采用解析解的Cg梯度： delta_Cg = 0.5 * (freq_ratio - 1.0 / freq_ratio) * Cg。使用的对数频率网格近似。
    stream_scale = 0.5 * float(alpha_s) * (freq_ratio - 1.0 / freq_ratio) * Cg * float(dt)
    normal_scale = float(alpha_n) * dtheta * Cg * float(dt)

    # 此处见 Appendix A 的 式 A.1。
    # e_s 代表Cg差异导致的GSE的分量，其沿着流向的方向
    sx = stream_scale * sin_t / dx  # sx = e_s_x, 但是后面做了空间网格归一化，所以除以了 dx。类似地，sy = e_s_y / dy。
    sy = stream_scale * cos_t / dy
    # e_n 代表方向差异导致的GSE的分量，其沿着法线方向。由于Appendix A中定义的法线方向是逆时针旋转90度，所以 e_n_x = -cos(theta)，e_n_y = sin(theta)，因此前面有个负号。
    nx = -normal_scale * cos_t / dx  # nx = e_n_x / dx, 但是 e_n_x = -cos_t，所以前面有个负号。类似地，ny = e_n_y / dy。
    ny = normal_scale * sin_t / dy

    # 此处就是将这些方向包络起来。这些角点定义了一个随谱方向旋转的矩形平均区域。
    corners = (
        (sx + nx, sy + ny),
        (-sx + nx, -sy + ny),
        (-sx - nx, -sy - ny),
        (sx - nx, sy - ny),
    )

    max_corner_extent = torch.stack(
        [torch.maximum(rx.abs(), ry.abs()).amax() for rx, ry in corners]
    ).amax()
    if max_corner_extent > 1.0 + 1e-6:
        raise ValueError(
            "The averaging rectangle extends beyond the nine-point stencil: "
            f"max normalized corner extent={float(max_corner_extent):.4f}. "
            "Reduce dt/alpha or increase dx/dy for this Appendix-A implementation."
        )

    weights = Cg.new_zeros((*Cg.shape, 3, 3))

    """关于下面如何分配权重，见Tolman文章的 A.5 的公式"""
    # 对于上下{-1,0,1}和左右{-1,0,1}的九点权重，根据Tolman提出的分配率，中间这个源点的本身占有1/3的比例的能量。
    # 即(0,0)天然就有 1/3的 初始值，后续根据流向和法线方向的偏移进行权重调整。
    _add_constant_offset(weights, 0, 0, Cg.new_full(Cg.shape, 1.0 / 3.0))

    # 遍历四个角点，最后填满weights，每个角点最多提供 1/6 的权重。
    # 对于每个角点，根据它在流向和法线方向上的偏移，进一步分配 1/6 的权重到九点中的不同位置。
    for rx, ry in corners:
        abs_x = rx.abs()
        abs_y = ry.abs()
        max_abs = torch.maximum(abs_x, abs_y)
        min_abs = torch.minimum(abs_x, abs_y)

        # Linear interpolation from center to the gray stencil-edge point:
        # center gets (1 - max_abs), the axis point gets (max_abs - min_abs),
        # and the diagonal point gets min_abs.
        center_w = (1.0 - max_abs) / 6.0
        axis_w = (max_abs - min_abs) / 6.0
        diag_w = min_abs / 6.0

        _add_constant_offset(weights, 0, 0, center_w)

        sign_x = torch.sign(rx).to(torch.int8)
        sign_y = torch.sign(ry).to(torch.int8)
        x_major = abs_x >= abs_y
        y_major = ~x_major

        # 匹配当前角点的位置 与 沿着流向偏移的位置（x_major）。对于匹配上的网格，增加这个角点赐予的 axis_w 的权重。
        # 处理 (-1,0), (1,0)两个分量的权重
        for ox in (-1, 1):
            mask = (x_major & (sign_x == ox)).to(Cg.dtype)
            _add_constant_offset(weights, ox, 0, axis_w * mask)

        # 匹配当前角点的位置 与 沿着法线偏移的网格位置（y_major）。对于匹配上的网格，增加这个角点赐予的 axis_w 的权重。
        # 处理 (0,-1), (0,1)两个分量的权重
        for oy in (-1, 1):
            mask = (y_major & (sign_y == oy)).to(Cg.dtype)
            _add_constant_offset(weights, 0, oy, axis_w * mask)

        # 匹配当前角点的位置 与 沿着流向和法线偏移的位置（sign_x == ox) & (sign_y == oy)）。对于匹配上的网格，增加这个角点赐予的 diag_w 的权重。
        # 处理 (-1,-1), (-1,1), (1,-1), (1,1)四个分量的权重
        for ox in (-1, 1):
            for oy in (-1, 1):
                mask = ((sign_x == ox) & (sign_y == oy)).to(Cg.dtype)
                _add_constant_offset(weights, ox, oy, diag_w * mask)

    min_weight = float(weights.amin().detach().cpu().item())
    if min_weight < -1e-6:
        raise RuntimeError(f"Negative GSE averaging weight found: {min_weight:.3e}")

    sum_error = (weights.sum(dim=(-1, -2)) - 1.0).abs().amax()
    if sum_error > 2e-5:
        raise RuntimeError(f"GSE weights are not normalized; max error={float(sum_error):.3e}")

    return weights


def _offset_slices(
    nx: int,
    ny: int,
    offset_x: int,
    offset_y: int,
) -> Tuple[slice, slice, slice, slice]:
    """Return source x/y slices and target x/y slices for a scatter offset."""

    src_x = slice(max(0, -offset_x), nx - max(0, offset_x))
    tgt_x = slice(max(0, offset_x), nx - max(0, -offset_x))
    src_y = slice(max(0, -offset_y), ny - max(0, offset_y))
    tgt_y = slice(max(0, offset_y), ny - max(0, -offset_y))
    return src_x, tgt_x, src_y, tgt_y


def _target_sea_mask_for_source(
    land_mask: torch.Tensor,
    offset_x: int,
    offset_y: int,
) -> torch.Tensor:
    """For each source cell, report whether the offset target is ocean."""

    _, nx, ny = land_mask.shape
    src_x, tgt_x, src_y, tgt_y = _offset_slices(nx, ny, offset_x, offset_y)
    out = torch.zeros_like(land_mask, dtype=torch.bool)
    out[:, src_x, src_y] = land_mask[:, tgt_x, tgt_y]
    return out


def prepare_land_aware_scatter_weights(
    weights: torch.Tensor,
    land_mask: torch.Tensor,
    renormalize_land_blocked: bool = True,
) -> torch.Tensor:
    """Mask land/out-of-domain targets and optionally renormalize per source.

    Args:
        weights: [B, H, W, D, F, 3, 3] source-to-target weights.
        land_mask: [B, H, W], True over sea.

    Returns:
        Effective weights with the same shape.  For sea source cells with at
        least one sea target, the effective weights sum to one when
        renormalization is enabled.
    """

    land_mask = land_mask.to(device=weights.device, dtype=torch.bool)
    effective = torch.zeros_like(weights)
    availability = torch.zeros_like(weights[..., 0, 0])

    # TODO：感觉当前这套方案存在缺陷，如果边界是periodic的，那么对于边界上的源格点来说，某些偏移可能会指向域外（而不是陆地），但是当前的实现会将这些偏移的权重置为0，这样就相当于丢失了这些能量。
    # 对于这种情况，可能需要额外的逻辑来处理周期边界条件，以确保能量不会因为边界而丢失。
    for ix, ox in enumerate((-1, 0, 1)):
        for iy, oy in enumerate((-1, 0, 1)):
            # 判断当前weights的分量ox, oy指向的目标格点是否是海洋格点，如果是海洋格点则保留权重，否则将权重置为0。这样就实现了对陆地和域外目标的屏蔽。
            target_mask = _target_sea_mask_for_source(land_mask, ox, oy).unsqueeze(-1).unsqueeze(-1)
            target_mask_f = target_mask.to(dtype=weights.dtype)
            effective[..., ix, iy] = weights[..., ix, iy] * target_mask_f
            availability = availability + effective[..., ix, iy]

    # 被陆地挡掉的权重，按比例重新分配给该源点剩余的可用海洋目标。
    if renormalize_land_blocked:
        effective = torch.where(
            availability.unsqueeze(-1).unsqueeze(-1) > 1e-12,
            effective / torch.clamp(availability, min=1e-12).unsqueeze(-1).unsqueeze(-1),
            torch.zeros_like(effective),
        )

    return effective


def scatter_by_weights(
    N: torch.Tensor,
    effective_weights: torch.Tensor,
    land_mask: torch.Tensor,
) -> torch.Tensor:
    """Conservative source-to-target scatter using precomputed 3x3 weights."""

    if effective_weights.shape != (*N.shape, 3, 3):
        raise ValueError(
            "effective_weights must have shape [*N.shape, 3, 3], "
            f"got {tuple(effective_weights.shape)} for N {tuple(N.shape)}"
        )

    land_mask = land_mask.to(device=N.device, dtype=torch.bool)
    sea_source = land_mask.unsqueeze(-1).unsqueeze(-1)
    source = torch.where(sea_source, N, torch.zeros_like(N))
    _, nx, ny, _, _ = N.shape
    out = torch.zeros_like(N)

    # Gather收集相邻格点的权重，然后以Scatter的方式将源格点的能量分散到目标格点上。
    # 对于每个偏移，根据effective_weights将源格点的能量分散到目标格点上。
    # 由于effective_weights已经考虑了陆地和边界的屏蔽以及重归一化，所以这里直接按照权重进行散射即可。
    for ix, ox in enumerate((-1, 0, 1)):
        for iy, oy in enumerate((-1, 0, 1)):
            contribution = source * effective_weights[..., ix, iy]
            src_x, tgt_x, src_y, tgt_y = _offset_slices(nx, ny, ox, oy)
            out[:, tgt_x, tgt_y, :, :] = out[:, tgt_x, tgt_y, :, :] + contribution[:, src_x, src_y, :, :]

    # 最后，这个out从0逐渐累加9个权重带来的contribution，最后得到再分配之后的结果，就是GSE之后的N_field.
    # 所以，与其说GSE是一种空间平均，不如说这是一种空间上的重分布：
    # 每个源格点的能量根据effective_weights被分散到周围的目标格点上，形成了一个新的能量分布，这个分布就是GSE之后的结果。
    # 而这个源格点只保留至少 1/3 的自身量值。
    return torch.where(sea_source, out, torch.zeros_like(out))


def apply_gse_spatial_averaging(
    N: torch.Tensor,
    Cg: torch.Tensor,
    land_mask: torch.Tensor,
    metadata: TensorDict,
    alpha_s: float,
    alpha_n: float,
    dt: float,
    renormalize_land_blocked: bool = True,
) -> torch.Tensor:
    """Apply the conservative scatter form of Tolman's spatial averaging.

    The paper states that energy should not be distributed onto land.  In this
    demo, the default is the conservative interpretation: if some of a source
    cell's nine stencil targets are land or outside the domain, their weights are
    redistributed over the remaining sea targets.  Set renormalize_land_blocked
    to False to observe the non-conservative "blocked energy is lost" variant.
    """

    if N.shape != Cg.shape:
        raise ValueError(f"N and Cg must have the same shape, got {N.shape} and {Cg.shape}")
    if N.ndim != 5:
        raise ValueError(f"N must have shape [B, H, W, D, F], got {tuple(N.shape)}")

    if land_mask.ndim == 5:
        land_mask = land_mask[..., 0, 0]
    if land_mask.ndim != 3:
        raise ValueError(f"land_mask must have shape [B, H, W], got {tuple(land_mask.shape)}")

    land_mask = land_mask.to(device=N.device, dtype=torch.bool)
    weights = compute_gse_average_weights(Cg, metadata, alpha_s=alpha_s, alpha_n=alpha_n, dt=dt)

    effective_weights = prepare_land_aware_scatter_weights(
        weights,
        land_mask,
        renormalize_land_blocked=renormalize_land_blocked,
    )
    return scatter_by_weights(N, effective_weights, land_mask)


def compute_conservative_advection_weights(
    Cg: torch.Tensor,
    metadata: TensorDict,
    dt: float,
    max_cfl: float = 0.95,
) -> torch.Tensor:
    """Compute one-step conservative bilinear translation weights.

    This is a compact demo advection operator, not a replacement for WADEN's
    QUICKEST scheme.  Its job here is to generate the same discrete-bin swell
    propagation pattern that exposes the GSE.  The fractional displacement must
    remain within the local 3x3 stencil.
    """

    theta = _as_tensor(metadata["theta"], Cg)
    dx = torch.clamp(_as_tensor(metadata["Dlon"], Cg), min=1e-8)
    dy = torch.clamp(_as_tensor(metadata["Dlat"], Cg), min=1e-8)

    shift_x = Cg * float(dt) * torch.sin(theta) / dx
    shift_y = Cg * float(dt) * torch.cos(theta) / dy
    max_shift = torch.maximum(shift_x.abs(), shift_y.abs()).amax()
    if max_shift > max_cfl + 1e-6:
        raise ValueError(
            "Demo advection displacement exceeds the 3x3 bilinear stencil: "
            f"max displacement={float(max_shift):.4f} cells, limit={max_cfl:.2f}. "
            "Reduce --dt or increase dx/dy."
        )

    frac_x = shift_x.abs()
    frac_y = shift_y.abs()
    sign_x = torch.sign(shift_x).to(torch.int8)
    sign_y = torch.sign(shift_y).to(torch.int8)
    weights = Cg.new_zeros((*Cg.shape, 3, 3))

    for ix, ox in enumerate((-1, 0, 1)):
        if ox == 0:
            wx = 1.0 - frac_x
        else:
            wx = torch.where(sign_x == ox, frac_x, torch.zeros_like(frac_x))
        for iy, oy in enumerate((-1, 0, 1)):
            if oy == 0:
                wy = 1.0 - frac_y
            else:
                wy = torch.where(sign_y == oy, frac_y, torch.zeros_like(frac_y))
            weights[..., ix, iy] = wx * wy

    sum_error = (weights.sum(dim=(-1, -2)) - 1.0).abs().amax()
    if sum_error > 2e-5:
        raise RuntimeError(f"Advection weights are not normalized; max error={float(sum_error):.3e}")
    return weights


def run_fractional_step_propagation(
    N0: torch.Tensor,
    Cg: torch.Tensor,
    land_mask: torch.Tensor,
    metadata: TensorDict,
    dt: float,
    steps: int,
    alpha_s: float | None = None,
    alpha_n: float | None = None,
) -> torch.Tensor:
    """Run demo propagation, optionally applying Tolman averaging each step."""

    advection_weights = prepare_land_aware_scatter_weights(
        compute_conservative_advection_weights(Cg, metadata, dt),
        land_mask,
        renormalize_land_blocked=True,
    )

    averaging_weights = None
    if alpha_s is not None and alpha_n is not None:
        averaging_weights = prepare_land_aware_scatter_weights(
            compute_gse_average_weights(Cg, metadata, alpha_s=alpha_s, alpha_n=alpha_n, dt=dt),
            land_mask,
            renormalize_land_blocked=True,
        )

    N = N0
    for _ in range(steps):
        N = scatter_by_weights(N, advection_weights, land_mask)
        if averaging_weights is not None:
            N = scatter_by_weights(N, averaging_weights, land_mask)
    return N


def exact_discrete_swell_propagation(state: DemoState, days: float) -> torch.Tensor:
    """Create the coarse-spectrum final field using exact bin-wise translation.

    This isolates the GSE from any numerical diffusion in the demo advection
    scheme.  For the ideal Cartesian/deep-water Tolman test, this exact
    translation followed by repeated local averaging is equivalent to applying
    the same averaging after each propagation step, because both operations are
    translation invariant for a fixed spectral bin.
    """

    age_seconds = float(days) * 24.0 * 3600.0
    batch, nx, ny, ndir, nfreq = state.N.shape
    x2, y2 = torch.meshgrid(state.x_km, state.y_km, indexing="ij")
    theta = _as_tensor(state.metadata["theta"], state.N).view(-1)
    out = torch.zeros_like(state.N)

    src_i = int(round(state.source_x_km / float((state.x_km[1] - state.x_km[0]).detach().cpu().item())))
    src_j = int(round(state.source_y_km / float((state.y_km[1] - state.y_km[0]).detach().cpu().item())))
    src_i = max(0, min(nx - 1, src_i))
    src_j = max(0, min(ny - 1, src_j))

    for d in range(ndir):
        sin_t = torch.sin(theta[d])
        cos_t = torch.cos(theta[d])
        for f in range(nfreq):
            amp = state.N[:, :, :, d, f].amax(dim=(1, 2))
            if float(amp.max().detach().cpu().item()) < 1e-8:
                continue
            cg = state.Cg[:, src_i, src_j, d, f]
            center_x = state.source_x_km + cg * age_seconds * sin_t / 1000.0
            center_y = state.source_y_km + cg * age_seconds * cos_t / 1000.0
            # 对每个频向 bin，能量在传播过程中保持不变，并且在空间上以高斯分布的形式扩散开来。
            # 高斯分布的中心位置由传播距离和方向之后的位置radius决定（均值），扩散程度由 initial_sigma_km 参数控制（方差）。
            for b in range(batch):
                radius2 = (x2 - center_x[b]) ** 2 + (y2 - center_y[b]) ** 2
                out[b, :, :, d, f] = amp[b] * torch.exp(-0.5 * radius2 / (state.initial_sigma_km**2))

    return torch.where(state.land_mask.unsqueeze(-1).unsqueeze(-1), out, torch.zeros_like(out))


def apply_repeated_averaging(
    N: torch.Tensor,
    Cg: torch.Tensor,
    land_mask: torch.Tensor,
    metadata: TensorDict,
    alpha_s: float,
    alpha_n: float,
    dt: float,
    passes: int,
) -> torch.Tensor:
    """Apply the same fractional-step averaging multiple times for visibility."""

    effective_weights = prepare_land_aware_scatter_weights(
        compute_gse_average_weights(Cg, metadata, alpha_s=alpha_s, alpha_n=alpha_n, dt=dt),
        land_mask,
        renormalize_land_blocked=True,
    )
    out = N
    for _ in range(passes):
        out = scatter_by_weights(out, effective_weights, land_mask)
    return out


def significant_wave_height(N: torch.Tensor, metadata: TensorDict) -> torch.Tensor:
    """Compute a demo Hs field from directional-frequency energy density."""

    df = _as_tensor(metadata["DFreq"], N)
    dtheta = _as_tensor(metadata["DTH"], N)
    energy = torch.sum(torch.clamp(N, min=0.0) * df * dtheta, dim=(-1, -2))
    return 4.0 * torch.sqrt(torch.clamp(energy, min=0.0))


def total_energy(N: torch.Tensor, state: DemoState) -> torch.Tensor:
    sea = state.land_mask.unsqueeze(-1).unsqueeze(-1).to(dtype=N.dtype)
    df = _as_tensor(state.metadata["DFreq"], N)
    dtheta = _as_tensor(state.metadata["DTH"], N)
    return torch.sum(N * sea * df * dtheta)


def spectral_total_max_relative_error(before: torch.Tensor, after: torch.Tensor, land_mask: torch.Tensor) -> float:
    sea = land_mask.unsqueeze(-1).unsqueeze(-1).to(dtype=before.dtype)
    b = torch.sum(before * sea, dim=(1, 2))
    a = torch.sum(after * sea, dim=(1, 2))
    err = (a - b).abs() / torch.clamp(b.abs(), min=1e-12)
    active = b.abs() > 1e-10
    if not torch.any(active):
        return 0.0
    return float(err[active].amax().detach().cpu().item())


def component_spatial_variance_km2(state: DemoState, N: torch.Tensor) -> float:
    d = state.selected_direction_index
    f = state.selected_frequency_index
    field = N[0, :, :, d, f] * state.land_mask[0].to(dtype=N.dtype)
    mass = torch.sum(field)
    if mass <= 1e-12:
        return 0.0

    x = state.x_km.view(-1, 1)
    y = state.y_km.view(1, -1)
    mx = torch.sum(field * x) / mass
    my = torch.sum(field * y) / mass
    var = torch.sum(field * ((x - mx) ** 2 + (y - my) ** 2)) / mass
    return float(var.detach().cpu().item())


def angular_energy_profile(
    state: DemoState,
    N: torch.Tensor,
    angle_bins: int = 144,
    min_radius_km: float = 450.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate Hs-like energy by angle around the source point."""

    Hs = significant_wave_height(N, state.metadata)[0]
    energy = (Hs**2) * state.land_mask[0].to(dtype=Hs.dtype)
    x = state.x_km.view(-1, 1)
    y = state.y_km.view(1, -1)
    dx = x - state.source_x_km
    dy = y - state.source_y_km
    radius = torch.sqrt(dx**2 + dy**2)

    # NeuralWave angle convention: 0 north, pi/2 east.
    angle = torch.remainder(torch.atan2(dx, dy), 2.0 * math.pi)
    active = radius >= min_radius_km

    angle_np = angle[active].detach().cpu().numpy()
    energy_np = energy[active].detach().cpu().numpy()
    profile, edges = np.histogram(
        angle_np,
        bins=angle_bins,
        range=(0.0, 2.0 * math.pi),
        weights=energy_np,
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, profile.astype(np.float64)


def circular_smooth(profile: np.ndarray, window: int = 13) -> np.ndarray:
    """Circular moving average for angular profiles."""

    if window % 2 == 0:
        raise ValueError("window must be odd")
    kernel = np.ones(window, dtype=np.float64) / float(window)
    pad = window // 2
    padded = np.concatenate([profile[-pad:], profile, profile[:pad]])
    return np.convolve(padded, kernel, mode="valid")


def gse_spoke_index(state: DemoState, N: torch.Tensor) -> float:
    """High-frequency angular contrast; lower means fewer discrete spokes."""

    _, profile = angular_energy_profile(state, N)
    if np.max(profile) <= 0.0:
        return 0.0
    smooth = circular_smooth(profile, window=13)
    active = smooth > (0.03 * np.max(smooth))
    if not np.any(active):
        active = profile > (0.03 * np.max(profile))
    residual = profile[active] - smooth[active]
    denom = np.sqrt(np.mean(smooth[active] ** 2)) + 1e-12
    return float(np.sqrt(np.mean(residual**2)) / denom)


def _plot_land_overlay(ax: plt.Axes, state: DemoState) -> None:
    land = (~state.land_mask[0]).detach().cpu().numpy().T
    alpha = np.where(land, 0.42, 0.0)
    extent = [
        float(state.x_km[0].cpu()),
        float(state.x_km[-1].cpu()),
        float(state.y_km[0].cpu()),
        float(state.y_km[-1].cpu()),
    ]
    ax.imshow(
        np.ones_like(land),
        origin="lower",
        extent=extent,
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        alpha=alpha,
        interpolation="nearest",
    )


def _image_panel(
    ax: plt.Axes,
    data_hw: torch.Tensor,
    state: DemoState,
    title: str,
    vmin: float,
    vmax: float,
    cmap: str,
) -> matplotlib.image.AxesImage:
    data = data_hw.detach().cpu().numpy().T
    extent = [
        float(state.x_km[0].cpu()),
        float(state.x_km[-1].cpu()),
        float(state.y_km[0].cpu()),
        float(state.y_km[-1].cpu()),
    ]
    im = ax.imshow(
        data,
        origin="lower",
        extent=extent,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        interpolation="bilinear",
    )
    _plot_land_overlay(ax, state)
    ax.plot(state.source_x_km, state.source_y_km, marker="+", color="white", markersize=8, markeredgewidth=1.4)
    ax.set_title(title)
    ax.set_xlabel("x / lon-like distance (km)")
    ax.set_ylabel("y / lat-like distance (km)")
    ax.set_aspect("equal")
    return im


def plot_demo_results(
    state: DemoState,
    N_before: torch.Tensor,
    N_weak: torch.Tensor,
    N_strong: torch.Tensor,
    output_dir: str | Path,
    strong_alpha_s: float,
    strong_alpha_n: float,
    steps: int,
) -> None:
    """Create Hs and single-component comparison figures."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    Hs_before = significant_wave_height(N_before, state.metadata)[0]
    Hs_weak = significant_wave_height(N_weak, state.metadata)[0]
    Hs_strong = significant_wave_height(N_strong, state.metadata)[0]
    hs_vmax = float(torch.stack([Hs_before, Hs_weak, Hs_strong]).amax().detach().cpu().item())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    titles = (
        "Coarse propagation\nwithout averaging",
        f"After alpha_s=alpha_n=0.75\n{steps} cumulative averaging steps",
        f"After alpha_s={strong_alpha_s:g}, alpha_n={strong_alpha_n:g}\n{steps} cumulative averaging steps",
    )
    ims = []
    for ax, data, title in zip(axes, (Hs_before, Hs_weak, Hs_strong), titles):
        ims.append(_image_panel(ax, data, state, title, 0.0, hs_vmax, "viridis"))
    cbar = fig.colorbar(ims[-1], ax=axes, shrink=0.85)
    cbar.set_label("Hs-like integrated height (demo units)")
    fig.suptitle("Tolman 2002 GSE spatial averaging: integrated spectrum")
    fig.savefig(output_dir / "gse_hs_comparison.png", dpi=220)
    plt.close(fig)

    d = state.selected_direction_index
    f = state.selected_frequency_index
    theta_deg = float((state.metadata["theta"].view(-1)[d] * 180.0 / math.pi).detach().cpu().item())
    freq_hz = float(state.metadata["freq"].view(-1)[f].detach().cpu().item())
    comp_before = N_before[0, :, :, d, f]
    comp_weak = N_weak[0, :, :, d, f]
    comp_strong = N_strong[0, :, :, d, f]
    comp_vmax = float(torch.stack([comp_before, comp_weak, comp_strong]).amax().detach().cpu().item())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    for ax, data, title in zip(axes, (comp_before, comp_weak, comp_strong), titles):
        _image_panel(ax, data, state, title, 0.0, comp_vmax, "magma")
    cbar = fig.colorbar(axes[-1].images[0], ax=axes, shrink=0.85)
    cbar.set_label("Single-bin spectral density (demo units)")
    fig.suptitle(f"Single spectral bin: theta={theta_deg:.1f} deg, f={freq_hz:.4f} Hz")
    fig.savefig(output_dir / "gse_component_comparison.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(1, 1, figsize=(8.2, 4.5), constrained_layout=True)
    for label, data, color in (
        ("without averaging", N_before, "#4c2882"),
        ("alpha=0.75", N_weak, "#1f9e89"),
        (f"alpha_s={strong_alpha_s:g}, alpha_n={strong_alpha_n:g}", N_strong, "#f2a900"),
    ):
        angles, profile = angular_energy_profile(state, data)
        profile = profile / max(np.max(profile), 1e-12)
        ax.plot(angles * 180.0 / math.pi, profile, label=f"{label} (GSE index={gse_spoke_index(state, data):.3f})", color=color)
    ax.set_xlim(0.0, 180.0)
    ax.set_xlabel("Propagation angle from source (deg; NeuralWave convention)")
    ax.set_ylabel("Normalized angular Hs-energy profile")
    ax.set_title("Angular spoke contrast diagnostic")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(output_dir / "gse_angular_profile.png", dpi=220)
    plt.close(fig)


def validate_demo(
    state: DemoState,
    baseline: torch.Tensor,
    weak: torch.Tensor,
    strong: torch.Tensor,
    alpha_s: float,
    alpha_n: float,
    dt: float,
    steps: int,
    seed: int,
    device: torch.device,
) -> None:
    """Run lightweight checks matching the plan's acceptance criteria."""

    if baseline.shape != state.N.shape or weak.shape != state.N.shape or strong.shape != state.N.shape:
        raise AssertionError("Propagation/averaging changed the [B, H, W, D, F] tensor shape.")

    weights = compute_gse_average_weights(state.Cg, state.metadata, alpha_s, alpha_n, dt)
    weight_sum_err = float((weights.sum(dim=(-1, -2)) - 1.0).abs().amax().detach().cpu().item())
    min_weight = float(weights.amin().detach().cpu().item())

    no_land_state = build_demo_state(include_land=False, device=device, seed=seed)
    no_land_after = apply_gse_spatial_averaging(
        no_land_state.N,
        no_land_state.Cg,
        no_land_state.land_mask,
        no_land_state.metadata,
        alpha_s=alpha_s,
        alpha_n=alpha_n,
        dt=dt,
    )
    no_land_rel = (
        (total_energy(no_land_after, no_land_state) - total_energy(no_land_state.N, no_land_state)).abs()
        / torch.clamp(total_energy(no_land_state.N, no_land_state).abs(), min=1e-12)
    )
    no_land_rel_value = float(no_land_rel.detach().cpu().item())
    if no_land_rel_value > 1e-5:
        raise AssertionError(f"No-land global conservation failed: relative error={no_land_rel_value:.3e}")

    baseline_energy = total_energy(baseline, state)
    weak_rel = float(((total_energy(weak, state) - baseline_energy).abs() / baseline_energy.clamp_min(1e-12)).detach().cpu())
    strong_rel = float(((total_energy(strong, state) - baseline_energy).abs() / baseline_energy.clamp_min(1e-12)).detach().cpu())
    for name, value in (("weak", weak_rel), ("strong", strong_rel)):
        if value > 1e-5:
            raise AssertionError(f"{name} averaging energy conservation failed: relative error={value:.3e}")

    weak_spec_err = spectral_total_max_relative_error(baseline, weak, state.land_mask)
    strong_spec_err = spectral_total_max_relative_error(baseline, strong, state.land_mask)

    before_var = component_spatial_variance_km2(state, baseline)
    weak_var = component_spatial_variance_km2(state, weak)
    strong_var = component_spatial_variance_km2(state, strong)
    if strong_var <= weak_var:
        raise AssertionError(
            "The stronger alpha case did not produce a larger single-bin spatial spread "
            f"(weak={weak_var:.3f}, strong={strong_var:.3f})."
        )

    baseline_gse = gse_spoke_index(state, baseline)
    weak_gse = gse_spoke_index(state, weak)
    strong_gse = gse_spoke_index(state, strong)
    if strong_gse > 0.70 * baseline_gse:
        raise AssertionError(
            "GSE alleviation is not strong enough: "
            f"baseline index={baseline_gse:.3f}, strong index={strong_gse:.3f}, "
            "required at least 30% reduction."
        )
    if strong_gse >= weak_gse:
        raise AssertionError(
            "The stronger alpha case did not reduce the GSE index more than alpha=0.75 "
            f"(weak={weak_gse:.3f}, strong={strong_gse:.3f})."
        )

    sea_count = int(state.land_mask.sum().detach().cpu().item())
    land_count = int((~state.land_mask).sum().detach().cpu().item())
    max_extent = normalized_corner_extent(state.Cg, state.metadata, alpha_s, alpha_n, dt)
    max_advect = float(
        torch.maximum(
            (state.Cg * dt * torch.sin(_as_tensor(state.metadata["theta"], state.Cg)) / _as_tensor(state.metadata["Dlon"], state.Cg)).abs(),
            (state.Cg * dt * torch.cos(_as_tensor(state.metadata["theta"], state.Cg)) / _as_tensor(state.metadata["Dlat"], state.Cg)).abs(),
        )
        .amax()
        .detach()
        .cpu()
        .item()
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


def normalized_corner_extent(
    Cg: torch.Tensor,
    metadata: TensorDict,
    alpha_s: float,
    alpha_n: float,
    dt: float,
) -> float:
    """Diagnostic: max normalized extent of r1..r4 before the stencil check."""

    theta = _as_tensor(metadata["theta"], Cg)
    dtheta = _as_tensor(metadata["DTH"], Cg)
    dx = _as_tensor(metadata["Dlon"], Cg)
    dy = _as_tensor(metadata["Dlat"], Cg)
    freq_ratio = float(_as_tensor(metadata["freq_ratio"], Cg).detach().cpu().item())
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    stream_scale = 0.5 * float(alpha_s) * (freq_ratio - 1.0 / freq_ratio) * Cg * float(dt)
    normal_scale = float(alpha_n) * dtheta * Cg * float(dt)
    sx = stream_scale * sin_t / dx
    sy = stream_scale * cos_t / dy
    nx = -normal_scale * cos_t / dx
    ny = normal_scale * sin_t / dy
    corners = (
        (sx + nx, sy + ny),
        (-sx + nx, -sy + ny),
        (-sx - nx, -sy - ny),
        (sx - nx, sy - ny),
    )
    extent = torch.stack([torch.maximum(rx.abs(), ry.abs()).amax() for rx, ry in corners]).amax()
    return float(extent.detach().cpu().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Tolman 2002 GSE spatial averaging on a NeuralWave-like tensor."
    )
    parser.add_argument("--alpha-s", type=float, default=1.5, help="Strong-case streamwise alpha.")
    parser.add_argument("--alpha-n", type=float, default=1.5, help="Strong-case normal alpha.")
    parser.add_argument("--dt", type=float, default=3600.0, help="Fractional-step averaging interval in seconds.")
    parser.add_argument("--days", type=float, default=3.5, help="Synthetic swell propagation time in days.")
    parser.add_argument("--steps", type=int, default=None, help="Override the number of cumulative averaging steps.")
    parser.add_argument("--output-dir", type=str, default="examples/outputs/gse_demo")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is not available.")
    if args.days <= 0.0:
        raise ValueError("--days must be positive.")

    device = torch.device(args.device)
    state = build_demo_state(device=device, seed=args.seed)
    steps = args.steps if args.steps is not None else int(round(args.days * 24.0 * 3600.0 / args.dt))
    if steps < 1:
        raise ValueError("The resolved number of propagation steps must be at least 1.")

    baseline = exact_discrete_swell_propagation(state, days=args.days)
    weak = apply_repeated_averaging(
        baseline,
        state.Cg,
        state.land_mask,
        state.metadata,
        alpha_s=0.75,
        alpha_n=0.75,
        dt=args.dt,
        passes=steps,
    )
    strong = apply_repeated_averaging(
        baseline,
        state.Cg,
        state.land_mask,
        state.metadata,
        alpha_s=args.alpha_s,
        alpha_n=args.alpha_n,
        dt=args.dt,
        passes=steps,
    )

    validate_demo(
        state,
        baseline,
        weak,
        strong,
        alpha_s=args.alpha_s,
        alpha_n=args.alpha_n,
        dt=args.dt,
        steps=steps,
        seed=args.seed,
        device=device,
    )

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
