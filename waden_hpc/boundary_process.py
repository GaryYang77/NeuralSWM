# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""
import torch
import torch.nn as nn
import gin
from typing import Optional, Callable, Dict, Any, Union
from abc import ABC, abstractmethod

from . import wavetypings
from . import flux_calculation
from . import tendencies


@gin.register
def update_period_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """Update the period boundary conditions using efficient vectorized operations."""
    # 准备掩码
    b, w, h = vars.shape[:3]
    device = vars.device
    
    # --- 水平方向 (W, dim=1) ---
    mask_left = torch.zeros((w, h), dtype=torch.bool, device=device); mask_left[0, :] = True
    mask_right = torch.zeros((w, h), dtype=torch.bool, device=device); mask_right[-1, :] = True
    
    # 应用左边界: vars_[:, 0, ...] = vars_[:, -2, ...]
    vars_after_left = torch.where(mask_left[None, :, :, None, None], vars[:, -2:-1, ...], vars)
    # 应用右边界: vars_[:, -1, ...] = vars_[:, 1, ...]
    vars_after_horizontal = torch.where(mask_right[None, :, :, None, None], vars[:, 1:2, ...], vars_after_left)

    # --- 垂直方向 (H, dim=2) ---
    mask_top = torch.zeros((w, h), dtype=torch.bool, device=device); mask_top[:, -1] = True
    mask_bottom = torch.zeros((w, h), dtype=torch.bool, device=device); mask_bottom[:, 0] = True

    # 应用下边界: vars_[:, :, 0, ...] = vars_[:, :, -2, ...]
    vars_after_bottom = torch.where(mask_bottom[None, :, :, None, None], vars_after_horizontal[..., -2:-1, :, :], vars_after_horizontal)
    # 应用上边界: vars_[:, :, -1, ...] = vars_[:, :, 1, ...]
    vars_final = torch.where(mask_top[None, :, :, None, None], vars_after_horizontal[..., 1:2, :, :], vars_after_bottom)

    return vars_final

@gin.register
def update_close_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """使用 torch.where 更新闭合边界条件（复制边界）。"""
    # 这个逻辑与 period boundary 非常相似，只是源数据不同
    b, w, h = vars.shape[:3]
    device = vars.device

    # 准备掩码 (与上面相同)
    mask_left = torch.zeros((w, h), dtype=torch.bool, device=device); mask_left[0, :] = True
    mask_right = torch.zeros((w, h), dtype=torch.bool, device=device); mask_right[-1, :] = True
    mask_top = torch.zeros((w, h), dtype=torch.bool, device=device); mask_top[:, -1] = True
    mask_bottom = torch.zeros((w, h), dtype=torch.bool, device=device); mask_bottom[:, 0] = True
    
    # 应用左边界: vars_[:, 0, ...] = vars_[:, 1, ...]
    vars_after_left = torch.where(mask_left[None, :, :, None, None], vars[:, 1:2, ...], vars)
    # 应用右边界: vars_[:, -1, ...] = vars_[:, -2, ...]
    vars_after_horizontal = torch.where(mask_right[None, :, :, None, None], vars[:, -2:-1, ...], vars_after_left)

    # 应用下边界: vars_[:, :, 0, ...] = vars_[:, :, 1, ...]
    vars_after_bottom = torch.where(mask_bottom[None, :, :, None, None], vars_after_horizontal[..., 1:2, :, :], vars_after_horizontal)
    # 应用上边界: vars_[:, :, -1, ...] = vars_[:, :, -2, ...]
    vars_final = torch.where(mask_top[None, :, :, None, None], vars_after_horizontal[..., -2:-1, :, :], vars_after_bottom)
    
    return vars_final

@gin.register
def update_absorb_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """保留内部区域，将边界设置为零"""
    mask_interior = torch.zeros_like(vars, dtype=torch.bool)
    mask_interior[:, 1:-1, 1:-1, :, :] = True
    return torch.where(mask_interior, vars, torch.tensor(0.0, device=vars.device, dtype=vars.dtype))


@gin.register
def update_absorb_boundary_global(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """保留内部区域，将边界设置为零"""
    mask_interior = torch.zeros_like(vars, dtype=torch.bool)
    mask_interior[:, :, 1:-1, :, :] = True
    return torch.where(mask_interior, vars, torch.tensor(0.0, device=vars.device, dtype=vars.dtype))

@gin.register
def update_simple_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """
    使用 torch.where 更新混合边界条件，保持张量形状不变。
    该边界在 W 维度上是吸收边界 (0)，在 H 维度上是周期性边界。
    """
    vars_with_absorb_boundary = update_absorb_boundary(vars)
    b, w, h = vars.shape[:3]
    device = vars.device
    
    mask_bottom_2d = torch.zeros((w, h), dtype=torch.bool, device=device)
    mask_bottom_2d[:, 0] = True  # H 维度的下边界
    mask_bottom_5d = mask_bottom_2d[None, :, :, None, None]

    mask_top_2d = torch.zeros((w, h), dtype=torch.bool, device=device)
    mask_top_2d[:, -1] = True # H 维度的上边界
    mask_top_5d = mask_top_2d[None, :, :, None, None]

    vars_with_bottom_updated = torch.where(
        mask_bottom_5d,
        vars[:, :, -2:-1, :, :], # 源: 原始张量的倒数第二行
        vars_with_absorb_boundary
    )

    vars_final = torch.where(
        mask_top_5d,
        vars[:, :, 1:2, :, :], # 源: 原始张量的第二行
        vars_with_bottom_updated
    )

    return vars_final

@gin.register
def apply_boundary_condition(
    spectra: wavetypings.FieldSpectra,
    boundary_condition: wavetypings.BoundaryCondition,
    mask: wavetypings.ValidMask
) -> wavetypings.FieldSpectra:
    """改为用 torch.where 来应用边界条件。"""
    mask_expanded = mask.unsqueeze(-1).unsqueeze(-1).expand_as(spectra)
    boundary_mask = boundary_condition.sum(dim=(-1, -2)) > 0
    boundary_mask_expanded = boundary_mask.unsqueeze(-1).unsqueeze(-1).expand_as(spectra)
    spectra_masked = torch.where(
        mask_expanded,
        spectra,
        torch.tensor(0.0, device=spectra.device, dtype=spectra.dtype)
    )
    final_spectra = torch.where(
        boundary_mask_expanded,
        boundary_condition,
        spectra_masked
    )
    return final_spectra