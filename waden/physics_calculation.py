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
from . import flux_calculation


@gin.register
def calculate_depth_dispersion_derivative(
    Cg: torch.Tensor, 
    wavenum: torch.Tensor, 
    freq: torch.Tensor, 
    depth: torch.Tensor
) -> torch.Tensor:
    """Calculate partial derivative of sigma with respect to depth."""
    mk_dsdd = depth * wavenum >= 5
    # Partial derivative of sigma for depth
    DsDd = (Cg * wavenum - 0.5 * freq * 2 * torch.pi) / depth
    DsDd[torch.isnan(DsDd)] = 0
    DsDd[mk_dsdd] = 0
    DsDd[DsDd < 0] = 0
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
            
            # Check for convergence
            if torch.max(torch.abs(k_upper - k_lower)) < self.tol:
                break

        k = (k_lower + k_upper) / 2  # Final wave number estimate

        # close boundary for land-area
        k[torch.isnan(k)] = 0; # close boundary for land-area
        return torch.round(k, decimals=3).squeeze(-2)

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
        n = 1/2 + (wavenum * depth) / torch.sinh(2 * wavenum * depth) 
        Cg = n * (sigma / wavenum)
        # Cg = freq / wavenum
        return Cg
