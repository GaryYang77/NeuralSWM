# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""

import torch
from typing import Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
from torch import nn
import gin

from . import wavetypings


@gin.register
class BasePhysicsCalculator(ABC):
    @abstractmethod
    def calculate_flux(
        self,
        N: wavetypings.FieldSpectra,
        Cg: wavetypings.GroupVelocity,
        target_dim: int = 1,
        **kwargs
    ) -> Tuple[wavetypings.FieldSpectra, wavetypings.FieldSpectra]:
        """
        Abstract method for calculating flux.
        
        Parameters:
        N : wavetypings.FieldSpectra
            Wave spectrum or field data
        Cg : wavetypings.GroupVelocity
            Group velocity
        target_dim : int
            Target dimension for flux calculation
            
        Returns:
            Tuple of (FLN_minus, FLN_plus)
        """
        pass


@gin.register
class FirstOrderFlux(BasePhysicsCalculator):
    """
    First order flux calculation scheme.
    Base class for wave propagation flux calculations.
    """
    
    def calculate_flux(
        self,
        N: wavetypings.FieldSpectra,
        Cg: wavetypings.GroupVelocity,
        land_mask: wavetypings.SeaMask,
        target_dim: int = 1
    ) -> Tuple[wavetypings.FieldSpectra, wavetypings.FieldSpectra]:
        """
        Calculate flux using first order scheme.
        land_mask: 1==sea, 0==land
        
        Returns:
            Tuple of (FLN_minus, FLN_plus)
        """
        land2sea_mask = ~land_mask & torch.roll(land_mask, -1, dims=target_dim)
        Cg = torch.where(land2sea_mask, torch.roll(Cg, -1, dims=target_dim), Cg)
        Cg_b = 0.5 * (torch.roll(Cg, 1, dims=target_dim) + Cg)
        N_upwind = torch.where(Cg_b >= 0, torch.roll(N, 1, dims=target_dim), N)
        FLN_minus = Cg_b * N_upwind
        FLN_plus = torch.roll(FLN_minus, -1, dims=target_dim)
        
        return FLN_minus, FLN_plus


@gin.register
class QuickestFlux(FirstOrderFlux):
    """
    QUICKEST scheme with ULTIMATE TVD limiter for 4D wave spectrum.
    Inherits from FirstOrderFlux and uses first order scheme for land boundaries.
    """
    
    def calculate_flux(
        self,
        N: wavetypings.FieldSpectra,
        Cg: wavetypings.GroupVelocity,
        Dgrid: torch.Tensor,
        target_dim: int = 1,
        land_mask: Optional[wavetypings.SeaMask] = None,
        dt: float = 1.0,
        CFL: float = 0.5
    ) -> Tuple[wavetypings.FieldSpectra, wavetypings.FieldSpectra]:
        """
        Calculate flux using QUICKEST scheme with ULTIMATE TVD limiter.
        See SUBROUTINE W3QCK3 in w3uqckmd.F90.
        
        Parameters:
        N : torch.Tensor
            4D action density distribution (b, lon, lat, dir, freq).
        Cg : torch.Tensor
            Group velocity.
        Dgrid : torch.Tensor
            Spatial step.
        target_dim : int
            Axis along which to propagate (1: lon, 2: lat, 3: dir, 4: freq).
        land_mask : torch.Tensor, optional
            Sea mask (1==sea, 0==land).
        dt : float
            Time step.
        CFL : float
            CFL number.
            
        Returns:
            Tuple of (FLN_minus, FLN_plus)
        """
        Dgrid = Dgrid.expand_as(N)
        Cg_b = 0.5 * (torch.roll(Cg, 1, dims=target_dim) + Cg)
        CFL = (Cg_b * dt) / Dgrid
        CU = torch.zeros_like(N)
        mask_Cg_b_positive = Cg_b >= 0
        CU[mask_Cg_b_positive] = (torch.roll(N, 2, dims=target_dim) - 2 * torch.roll(N, 1, dims=target_dim) + N)[mask_Cg_b_positive] / (Dgrid[mask_Cg_b_positive]**2)
        CU[~mask_Cg_b_positive] = (torch.roll(N, 1, dims=target_dim) - 2 * N + torch.roll(N, -1, dims=target_dim))[~mask_Cg_b_positive] / (Dgrid[~mask_Cg_b_positive]**2)
        
        # Calculate Nb (flux at the left boundary)
        Nb = 0.5 * ((1 + CFL) * torch.roll(N.clone(), 1, dims=target_dim) + (1 - CFL) * N.clone()) - (1 - CFL**2) / 6 * CU * Dgrid**2
        # Apply ULTIMATE TVD limiter
        Nb = self._apply_tvd_limiter(N, Cg_b, Nb, CFL, target_dim)
        # Handle land boundaries using first order scheme
        if land_mask is not None:
            FLN_minus, FLN_plus = self._handle_land_boundaries(N, Cg, Cg_b, Nb, land_mask, target_dim)
        else:
            # flux at the left boundary (Fi,-)
            FLN_minus = Cg_b * Nb
            FLN_plus = torch.roll(FLN_minus, -1, dims=target_dim)
        
        return FLN_minus, FLN_plus
    
    def _apply_tvd_limiter(
        self, 
        N: torch.Tensor, 
        Cg_b: torch.Tensor, 
        Nb: torch.Tensor, 
        CFL: torch.Tensor, 
        target_dim: int
    ) -> torch.Tensor:
        """Apply ULTIMATE TVD limiter, see manual v6.07 at Page 139."""
        N_c = torch.where(Cg_b >= 0, torch.roll(N, 1, dims=target_dim), N)
        N_u = torch.where(Cg_b >= 0, torch.roll(N, 2, dims=target_dim), torch.roll(N, -1, dims=target_dim))
        N_d = torch.where(Cg_b >= 0, N, torch.roll(N, 1, dims=target_dim))
        
        DQ = N_d - N_u  # downstream - upstream
        DQNZ = DQ.clone()
        DQNZ[(DQ <= 1e-15) & (DQ >= 0)] = 1e-15  # avoid division by zero
        DQNZ[(DQ >= -1e-15) & (DQ <= 0)] = -1e-15
        
        Nc_tilde = (N_c - N_u) / DQNZ  # QCN
        Nc_tilde = torch.clamp(Nc_tilde, -0.1, 1.1)  # limit Nc_tilde to [-0.1, 1.1]
        
        # Apply limiter conditions
        Nb_tilde = torch.maximum((Nb - N_u) / DQNZ, Nc_tilde)  # QBN
        
        Nclimit = Nc_tilde / torch.maximum(torch.tensor(1e-10), torch.abs(CFL))
        Nb_tilde = torch.minimum(Nb_tilde, torch.minimum(torch.tensor(1.0), Nclimit))
        
        Nb_rev = N_u + Nb_tilde * DQ  # reverse calculation
        CFAC = (2 * torch.abs(Nc_tilde - 0.5)).to(torch.int32)  # mixing coefficient
        Nb = (1-CFAC) * Nb_rev + CFAC * N_c
        
        return Nb
    
    def _handle_land_boundaries(
        self,
        N: torch.Tensor,
        Cg: torch.Tensor,
        Cg_b: torch.Tensor,
        Nb: torch.Tensor,
        land_mask: torch.Tensor,
        target_dim: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Handle land boundaries using first order scheme."""
        # Identify neighbor land points
        neighbor_land_mask = (
            (land_mask == 0) | 
            (torch.roll(land_mask, 1, target_dim) == 0) | 
            (torch.roll(land_mask, -1, target_dim) == 0)
        )
        
        # Use first order scheme for land boundaries
        FLN_minus_1order, _ = super().calculate_flux(N, Cg, land_mask, target_dim)
        FLN_minus = torch.where(neighbor_land_mask, FLN_minus_1order, Cg_b * Nb)
        
        # Calculate FLN_plus
        FLN_plus = torch.roll(FLN_minus, -1, dims=target_dim)
        sea2land_mask = land_mask & ~torch.roll(land_mask, -1, dims=target_dim) & (Cg >= 0)
        FLN_plus = torch.where(sea2land_mask, Cg * N, FLN_plus)
        
        return FLN_minus, FLN_plus


@gin.configurable
class WavenumberFlux(QuickestFlux):
    """
    QUICKEST scheme with ULTIMATE TVD limiter for 4D wave spectrum, for wavenumber k.
    """
    
    def calculate_flux(
        self,
        N: wavetypings.FieldSpectra,
        Cg: wavetypings.GroupVelocity,
        wavenum: torch.Tensor,
        target_dim: int = 1,
        land_mask: Optional[wavetypings.SeaMask] = None,
        dt: float = 1.0,
        CFL: float = 0.5,
        khf: float = 1.0,
        m: float = 5.0
    ) -> Tuple[wavetypings.FieldSpectra, wavetypings.FieldSpectra]:
        """
        QUICKEST scheme with ULTIMATE TVD limiter for 4D wave spectrum, for wavenumber k.
        """
        # Calculate wavenumber-specific grid spacing
        Dgrid = self._calculate_wavenumber_grid(wavenum, target_dim)
        
        # Use parent class method for most of the calculation
        FLN_minus, FLN_plus = super().calculate_flux(
            N=N, 
            Cg=Cg, 
            Dgrid=Dgrid, 
            target_dim=target_dim, 
            land_mask=land_mask,
            dt=dt,
            CFL=CFL
        )
        
        # Apply wavenumber-specific boundary conditions
        FLN_minus, FLN_plus = self._apply_wavenumber_boundaries(
            FLN_minus, FLN_plus, N, Cg, wavenum, target_dim, khf, m
        )
        
        return FLN_minus, FLN_plus
    
    def _calculate_wavenumber_grid(self, wavenum: torch.Tensor, target_dim: int) -> torch.Tensor:
        """Calculate grid spacing for wavenumber dimension."""
        k_center = wavenum
        k_cell_boundary = 0.5 * (torch.roll(k_center, 1, dims=target_dim) + k_center)
        DX1 = torch.roll(k_cell_boundary, -1, dims=target_dim) - k_cell_boundary
        DX2 = torch.roll(k_center, -1, dims=target_dim) - k_center
        DX1[DX1 == 0] = 1e-5
        DX2[DX2 == 0] = 1e-5
        return DX2
    
    def _apply_wavenumber_boundaries(
        self, 
        FLN_minus: torch.Tensor, 
        FLN_plus: torch.Tensor, 
        N: torch.Tensor, 
        Cg: torch.Tensor, 
        wavenum: torch.Tensor, 
        target_dim: int,
        khf: float,
        m: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply wavenumber-specific boundary conditions."""
        # Handle low wavenumber boundary - set flux to zero
        FLN_minus = FLN_minus.clone()
        if target_dim == -1 or target_dim == FLN_minus.ndim - 1:
            FLN_minus[..., 0] = 0
        else:
            # For other dimensions, use appropriate indexing
            slice_obj = [slice(None)] * FLN_minus.ndim
            slice_obj[target_dim] = 0
            FLN_minus[tuple(slice_obj)] = 0
        
        # Handle high wavenumber boundary with parametric tail
        tt = (wavenum >= khf).nonzero(as_tuple=True)
        if len(tt[-1]) != 0:
            khf_index = tt[-1][-1].item()
            Cg_b = 0.5 * (torch.roll(Cg, 1, dims=target_dim) + Cg)
            
            if target_dim == -1 or target_dim == FLN_minus.ndim - 1:
                N_hf = N[..., khf_index]
                FLN_minus[..., -1] = Cg_b[..., -1] * N_hf * (Cg[..., -1] / khf) ** (-m - 2)
            else:
                slice_obj_hf = [slice(None)] * N.ndim
                slice_obj_hf[target_dim] = khf_index
                N_hf = N[tuple(slice_obj_hf)]
                
                slice_obj_last = [slice(None)] * FLN_minus.ndim
                slice_obj_last[target_dim] = -1
                FLN_minus[tuple(slice_obj_last)] = (
                    Cg_b[tuple(slice_obj_last)] * N_hf * 
                    (Cg[tuple(slice_obj_last)] / khf) ** (-m - 2)
                )
        
        # Recalculate FLN_plus
        FLN_plus = torch.roll(FLN_minus, -1, dims=target_dim)
        
        return FLN_minus, FLN_plus


# Factory functions
@gin.configurable
def create_flux_calculator(
    scheme: str = "first_order",
    **kwargs
) -> BasePhysicsCalculator:
    """
    Factory function to create flux calculators.
    
    Parameters:
    scheme : str
        Type of flux scheme ("first_order", "quickest", "wavenumber")
    **kwargs : dict
        Additional parameters for specific schemes
        
    Returns:
        BasePhysicsCalculator instance
    """
    if scheme.lower() == "first_order":
        return FirstOrderFlux()
    elif scheme.lower() == "quickest":
        return QuickestFlux()
    elif scheme.lower() == "wavenumber":
        return WavenumberFlux()
    else:
        raise ValueError(f"Unknown flux scheme: {scheme}")


@gin.configurable
def calculate_flux(
    N: wavetypings.FieldSpectra,
    Cg: wavetypings.GroupVelocity,
    scheme: str = "first_order",
    target_dim: int = 1,
    **kwargs
) -> Tuple[wavetypings.FieldSpectra, wavetypings.FieldSpectra]:
    """
    Factory function for flux calculation.
    
    Parameters:
    N : wavetypings.FieldSpectra
        Wave spectrum or field data
    Cg : wavetypings.GroupVelocity
        Group velocity
    scheme : str
        Flux calculation scheme ("first_order", "quickest", "wavenumber")
    target_dim : int
        Target dimension for flux calculation
    **kwargs : dict
        Additional parameters specific to each scheme:
        - For quickest: Dgrid, land_mask, dt, CFL
        - For wavenumber: wavenum, land_mask, dt, CFL, khf, m
        
    Returns:
        Tuple of (FLN_minus, FLN_plus)
    """
    calculator = create_flux_calculator(scheme)
    return calculator.calculate_flux(N=N, Cg=Cg, target_dim=target_dim, **kwargs)


# Backward compatibility functions
@gin.register
def pr1flux(
    N: wavetypings.FieldSpectra,
    Cg: wavetypings.GroupVelocity,
    land_mask: wavetypings.SeaMask,
    target_dim: int = 1
) -> wavetypings.FieldSpectra:
    """Backward compatibility function for first order flux."""
    return calculate_flux(N, Cg, scheme="first_order", target_dim=target_dim, land_mask=land_mask)


@gin.register
def qckflux(
    N: wavetypings.FieldSpectra,
    Cg: wavetypings.GroupVelocity,
    land_mask: wavetypings.SeaMask,
    Dgrid: torch.Tensor,
    dt: float = 1.0,
    CFL: float = 0.5,
    target_dim: int = 1
) -> wavetypings.FieldSpectra:
    """Backward compatibility function for QUICKEST flux."""
    return calculate_flux(
        N, Cg, scheme="quickest", target_dim=target_dim, 
        land_mask=land_mask, Dgrid=Dgrid, dt=dt, CFL=CFL
    )


def qckflux4k(
    spectra: wavetypings.FieldSpectra,
    Cg: wavetypings.GroupVelocity,
    wavenum: torch.Tensor,
    mask: Optional[wavetypings.SeaMask] = None,
    dt: float = 1.0,
    CFL: float = 0.5,
    khf: float = 1.0,
    m: float = 5.0,
    target_dim: int = 1
) -> wavetypings.FieldSpectra:
    """Backward compatibility function for wavenumber flux."""
    return calculate_flux(
        spectra, Cg, scheme="wavenumber", target_dim=target_dim,
        wavenum=wavenum, land_mask=mask, dt=dt, CFL=CFL, khf=khf, m=m
    )