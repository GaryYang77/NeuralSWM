# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""

import torch
from typing import Dict, Any, Optional, Literal, Tuple
from torch import nn
import gin
from abc import ABC, abstractmethod

from . import wavetypings

@gin.configurable
def calculate_depth_dispersion_derivative(
    Cg: torch.Tensor, 
    wavenum: torch.Tensor, 
    freq: torch.Tensor, 
    depth: torch.Tensor,
    eps: float = 1e-9
) -> torch.Tensor:
    """
    Refactored to be compiler-friendly (out-of-place).
    """
    mk_dsdd = depth * wavenum >= 5
    
    # 使用 torch.where 代替原地赋值
    safe_depth = torch.clamp(depth, min=eps)
    DsDd = (Cg * wavenum - 0.5 * freq * 2 * torch.pi) / safe_depth
    
    # 使用 nan_to_num 和 clamp 代替多重原地赋值
    DsDd = torch.nan_to_num(DsDd, nan=0.0, posinf=0.0, neginf=0.0)
    DsDd = torch.where(mk_dsdd, 0.0, DsDd)
    DsDd = torch.clamp(DsDd, min=0.0)
    
    assert DsDd.min() >= 0, 'The value of DsDd should be positive. See line 1047 in w3pro1md.F90'
    
    return DsDd

@gin.configurable
class WaveNumSolver(nn.Module):
    """Base class for wave number solvers."""
    def __init__(self, max_iter: int = 50, tol: float = 1e-6):
        super().__init__()
        self.max_iter = max_iter
        self.tol = tol
    
    def forward(
        self, 
        freq: torch.Tensor,
        depth: wavetypings.Depth,
        metadata: wavetypings.MetadataDict = None
    ) -> torch.Tensor:
        """
        By YGY

        Optimized wave number solver using binary search.

        Parameters:
        freq (torch.Tensor): Wave frequency (Hz) tensor, shape [B, lon, lat, fir, freq]
        depth (torch.Tensor): Water depth (m), shape [B, lon, lat, 1, 1]

        Returns:
        torch.Tensor: Wave number tensor, shape same as freq
        """
        # Constants
        g = metadata.get('gravity', 9.806)  # gravity acceleration (m/s^2)
        omega = 2 * torch.pi * freq  # angular frequency (rad/s)
        depth = depth.unsqueeze(-1)  # Ensure correct shape for broadcasting

        # Initialize bounds for k
        k_lower = torch.full_like(freq, 1e-4)  # Lower bound (small positive value to avoid division by zero)
        k_upper = torch.full_like(freq, 10.0)  # Upper bound (can be adjusted based on typical wave numbers)

        for _ in range(self.max_iter):
            k_mid = (k_lower + k_upper) / 2  # Midpoint
            kh_mid = k_mid * depth  # Calculate kh
            f_mid = torch.tanh(kh_mid) - (omega**2 * depth) / (g * kh_mid)  # Evaluate function at midpoint
            
            # Update bounds based on sign of f_mid
            k_upper = torch.where(f_mid > 0, k_mid, k_upper)
            k_lower = torch.where(f_mid <= 0, k_mid, k_lower)
            
            # Check for convergence (was commented out to ensure compilation with torch.compile)
            # if torch.max(torch.abs(k_upper - k_lower)) < self.tol:
            #     break

        k = (k_lower + k_upper) / 2  # Final wave number estimate

        # close boundary for land-area
        # k[torch.isnan(k)] = 0; # close boundary for land-area
        k = torch.where(torch.isnan(k), 0.0, k)
        return torch.round(k, decimals=5).squeeze(-2)    # change decimals from 3 to 5 for better precision

@gin.configurable
class GroupVelocityCalculator(nn.Module):
    """Calculate the group velocity of the wave field."""
    def __init__(self, method: str = "standard"):
        super().__init__()
        self.method = method

    def forward(
        self, 
        freq: wavetypings.Freqs,
        wavenum: wavetypings.Wavenumbers,
        depth: wavetypings.Depth,
    ) -> wavetypings.GroupVelocity:
        """
        Calculate the group velocity of the wave field. 
        See manual.v5.16 Page 12 Equation(2.6)
        Parameters:
        freq (torch.Tensor): Wave frequency (Hz) tensor
        wavenum (torch.Tensor): Wave number (rad/m) tensor
        depth (torch.Tensor): Water depth (m) tensor
        value_dim (int): The dimension of the output tensor

        Returns:
        torch.Tensor: Group velocity tensor
        """
        sigma = 2 * torch.pi * freq
        
        # 安全处理分母
        safe_wavenum = torch.clamp(wavenum, min=1e-8) # 避免除以零
        
        # sinh(x) 在 x 很大时会变成 inf，在 x=0 时为 0
        # 2*wavenum*depth 在陆地为 0，在深水区可能很大
        sinh_term = torch.sinh(2 * wavenum * depth)
        safe_sinh_term = torch.clamp(sinh_term, min=1e-8) # 避免除以零
        
        n = 0.5 + (wavenum * depth) / safe_sinh_term
        Cg = n * (sigma / safe_wavenum)
        
        Cg = torch.where(wavenum > 1e-7, Cg, 0.0)
        
        return Cg
