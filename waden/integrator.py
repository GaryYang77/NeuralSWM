# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""
import torch
import torch.nn as nn
import gin
from typing import Optional, Callable, Dict, Any
from abc import ABC, abstractmethod

from . import wavetypings
from . import tendencies
from . import boundary_process


@gin.register
class OperatorSplittingIntegrator(nn.Module):
    """
    Operator splitting time integration scheme.
    """
    def __init__(
        self,
        tendency_functions: tendencies.BaseTendency,
        boundary_update_func: Optional[Callable] = None,
    ):
        super().__init__()
        self.tendency_functions = tendency_functions
        self.boundary_update_func = boundary_update_func
    
    def integrate(
        self,
        initial_spectra: wavetypings.FieldSpectra,
        dt: float,
        **kwargs
    ) -> wavetypings.FieldSpectra:
        tendency = self.tendency_functions(initial_spectra, dt, **kwargs)
        spectra = initial_spectra + tendency * dt
        if self.boundary_update_func is not None:
            spectra = self.boundary_update_func(spectra)
        return spectra


@gin.configurable('ModelAdvance')
class ModelAdvance(nn.Module):
    """
    Operator splitting time integration scheme.
    
    Splits the integration into spatial and spectral sub-steps,
    allowing different time steps for different processes.
    """
    def __init__(
        self,
        x_tendency: tendencies.XTendency = gin.REQUIRED,
        y_tendency: tendencies.YTendency = gin.REQUIRED,
        th_tendency: tendencies.ThetaTendency = gin.REQUIRED,
        k_tendency: tendencies.KTendency = gin.REQUIRED,
        stot_advance: nn.Module = gin.REQUIRED,
        boundary_update_func: Callable = gin.REQUIRED,
        apply_boundary_func: Callable = gin.REQUIRED
    ):
        """
        Initialize operator splitting integrator.
        """
        super().__init__()

        self.x_tendency = x_tendency
        self.y_tendency = y_tendency
        self.th_tendency = th_tendency
        self.k_tendency = k_tendency
        self.stot_advance = stot_advance
        self.boundary_update_func = boundary_update_func
        self.apply_boundary_func = apply_boundary_func

    def forward(self,
        spectra: wavetypings.FieldSpectra,
        stot: wavetypings.StotSpectra,
        depth: wavetypings.Depth,
        metadata: wavetypings.MetadataDict,
        mask: wavetypings.ValidMask,
        boundary_condition: wavetypings.BoundaryCondition,
        **kwargs
    ) -> wavetypings.FieldSpectra:
        """
        Integrate using operator splitting with dynamic time stepping.
        
        Args:
            spectra: Initial wave spectra
            metadata: Dictionary containing time step information
            **kwargs: Additional parameters
        
        Returns:
            Updated state after integration
        """
        yfirst = metadata.get('yfirst', True)
        dt_global = metadata.get('dt_global', 3600)
        dt_x = metadata.get('dt_x', 1800)
        dt_y = metadata.get('dt_y', 1800)
        dt_th = metadata.get('dt_th', 600)
        dt_k = metadata.get('dt_k', 600)
        dt_stot = metadata.get('dt_stot', 300)

        # depth = self.boundary_update_func(depth)
        land_mask = depth > 0
        depthx = torch.cat((depth[:,-2:-1,:,:,:], depth[:,:,:,:,:], depth[:,0:1,:,:,:]), dim=1)
        depthy = torch.cat((depth[:,:,-2:-1,:,:], depth[:,:,:,:,:], depth[:,:,0:1,:,:]), dim=2)
        DdDx = 0.5 * (torch.diff(depthx[:,:-1,:,:,:], dim=1) + torch.diff(depthx[:,1:,:,:,:], dim=1)) / metadata['Dlon']
        DdDy = 0.5 * (torch.diff(depthy[:,:,:-1,:,:], dim=2) + torch.diff(depthy[:,:,1:,:,:], dim=2)) / metadata['Dlat']
        if metadata['coordinate_type'] == 'Spherical':
            DdDx = DdDx / (metadata['r_earth'] * metadata['cosLAT'])
            DdDy = DdDy / metadata['r_earth']
        DdDx[~land_mask] = 0; DdDy[~land_mask] = 0

        metadata['wavenum'][~land_mask.expand_as(metadata['wavenum'])] = 0
        metadata['Cg'][~land_mask.expand_as(metadata['Cg'])] = 0

        # Calculate minimum time step for integration
        active_dts = []
        if dt_x > 0:
            active_dts.append(dt_x)
        if dt_y > 0:
            active_dts.append(dt_y)
        if dt_th > 0:
            active_dts.append(dt_th)
        if dt_k > 0:
            active_dts.append(dt_k)
        if dt_stot > 0:
            active_dts.append(dt_stot)
        
        if not active_dts:
            return spectra
            
        dt_min = min(active_dts)
        dt_step = 0.0
        
        # Track next integration time for each component
        next_x_time = dt_x if dt_x > 0 else float('inf')
        next_y_time = dt_y if dt_y > 0 else float('inf')
        next_th_time = dt_th if dt_th > 0 else float('inf')
        next_k_time = dt_k if dt_k > 0 else float('inf')
        next_stot_time = dt_stot if dt_stot > 0 else float('inf')
        
        while dt_step < dt_global:
            dt_step += dt_min
            if dt_step > dt_global:
                dt_step = dt_global

            # Check which components need integration at this time step
            integrate_x = dt_x > 0 and dt_step >= next_x_time
            integrate_y = dt_y > 0 and dt_step >= next_y_time
            integrate_th = dt_th > 0 and dt_step >= next_th_time
            integrate_k = dt_k > 0 and dt_step >= next_k_time
            integrate_stot = dt_stot > 0 and dt_step >= next_stot_time
            
            # Spectral integration (half step before spatial)
            if integrate_th:
                th_tend = self.th_tendency(
                    spectra, dt=dt_th, metadata=metadata,
                    depth=depth, DdDx=DdDx, DdDy=DdDy
                )
                spectra[:,1:-1,1:-1,:,:] += 0.5 * dt_th * th_tend
                spectra.clamp_(min=0.0)
            if integrate_k:
                k_tend = self.k_tendency(
                    spectra, dt=dt_k, metadata=metadata,
                    depth=depth, DdDx=DdDx, DdDy=DdDy
                )
                spectra[:,1:-1,1:-1,:,:] += 0.5 * dt_k * k_tend
                spectra.clamp_(min=0.0)
            
            # Spatial integration
            if yfirst:
                if integrate_y:
                    spectra = self.apply_boundary_func(spectra, boundary_condition, mask)
                    y_tend = self.y_tendency(
                        spectra, dt=dt_y, metadata=metadata,
                        land_mask=land_mask
                    )
                    spectra += dt_y * y_tend
                    spectra.clamp_(min=0.0)
                    spectra = self.boundary_update_func(spectra)
                if integrate_x:
                    spectra = self.apply_boundary_func(spectra, boundary_condition, mask)
                    x_tend = self.x_tendency(
                        spectra, dt=dt_x, metadata=metadata,
                        land_mask=land_mask
                    )
                    spectra += dt_x * x_tend
                    spectra.clamp_(min=0.0)
                    spectra = self.boundary_update_func(spectra)
                yfirst = not yfirst
            else:
                if integrate_x:
                    spectra = self.apply_boundary_func(spectra, boundary_condition, mask)
                    x_tend = self.x_tendency(
                        spectra, dt=dt_x, metadata=metadata,
                        land_mask=land_mask
                    )
                    spectra += dt_x * x_tend
                    spectra.clamp_(min=0.0)
                    spectra = self.boundary_update_func(spectra)
                if integrate_y:
                    spectra = self.apply_boundary_func(spectra, boundary_condition, mask)
                    y_tend = self.y_tendency(
                        spectra, dt=dt_y, metadata=metadata,
                        land_mask=land_mask
                    )
                    spectra += dt_y * y_tend
                    spectra.clamp_(min=0.0)
                    spectra = self.boundary_update_func(spectra)
                yfirst = not yfirst
            
            # Spectral integration (half step after spatial)
            if integrate_th:
                th_tend = self.th_tendency(
                    spectra, dt=dt_th, metadata=metadata,
                    depth=depth, DdDx=DdDx, DdDy=DdDy
                )
                spectra[:,1:-1,1:-1,:,:] += 0.5 * dt_th * th_tend
                spectra.clamp_(min=0.0)
            if integrate_k:
                k_tend = self.k_tendency(
                    spectra, dt=dt_k, metadata=metadata,
                    depth=depth, DdDx=DdDx, DdDy=DdDy
                )
                spectra[:,1:-1,1:-1,:,:] += 0.5 * dt_k * k_tend
                spectra.clamp_(min=0.0)
            
            # Source term integration
            if integrate_stot:
                spectra = self.boundary_update_func(spectra)
                spectra = self.apply_boundary_func(spectra, boundary_condition, mask)
                spectra = self.stot_advance(
                    spectra, stot, dt=dt_stot, metadata=metadata, mask=mask
                )
                spectra.clamp_(min=0.0)
            
            # Update next integration times
            if integrate_x:
                next_x_time += dt_x
            if integrate_y:
                next_y_time += dt_y
            if integrate_th:
                next_th_time += dt_th
            if integrate_k:
                next_k_time += dt_k
            if integrate_stot:
                next_stot_time += dt_stot
        
        spectra = self.boundary_update_func(spectra)
        spectra = self.apply_boundary_func(spectra, boundary_condition, mask)
        spectra.clamp_(min=0.0)
        return spectra

@gin.register
class SimpleStotIntegrator(nn.Module):
    """
    Simple source term integrator using a semi-implicit scheme.
    """

    def __init__(self, method: str = "explicit"):
        super().__init__()
        self.method = method

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        stot: wavetypings.FieldSpectra,
        dt: float,
        metadata: wavetypings.MetadataDict,
        mask: wavetypings.ValidMask
    ) -> wavetypings.FieldSpectra:
        # Simple integration logic (placeholder)
        spectra[mask] += stot[mask] * dt * 0.01
        return spectra


@gin.register
class StotIntegrator(nn.Module):
    def __init__(self, epsilon=1.0, dt_min=0.05, xp=0.15, xr=0.10, xf=0.05, alpha=0.62e-4):
        """
        Non-ice source term integrator implementing semi-implicit integration scheme
        based on WAVEWATCH III methodology.
        
        Args:
            epsilon: Offset parameter for semi-implicit scheme (default: 1.0)
            dt_min: Minimum time step (default: 0.05)
            xp, xr, xf: User-defined constants for dynamic time stepping
            alpha: PM spectrum energy level parameter
        """
        super(StotIntegrator, self).__init__()
        self.epsilon = epsilon
        self.dt_min = dt_min
        self.xp = xp
        self.xr = xr
        self.xf = xf
        self.alpha = alpha
    
    def integrate(self, spectra, stot, dt_global=1.0, freq=None, max_substeps=10):
        """
        Integrate source terms using semi-implicit scheme with dynamic time stepping.
        
        Args:
            spectra: Wave action density [B, W, H, D, F] where D=directions, F=frequencies
            stot: Source term [B, W, H, D, F] in units of ∂N/∂t
            dt_global: Global time step (default: 1.0)
            freq: Frequency array [F] for parametric calculations
            max_substeps: Maximum number of dynamic substeps
            
        Returns:
            Updated spectra after source term integration
        """
        device = spectra.device
        B, W, H, D, F = spectra.shape
        
        # Initialize output
        N_new = spectra.clone()
        
        # If no frequencies provided, create a default array
        if freq is None:
            freq = torch.linspace(0.04, 1.0, F, device=device)
        
        # Calculate wavenumber (deep water approximation: k = ω²/g)
        g = 9.81  # gravity
        omega = 2 * torch.pi * freq
        k = omega**2 / g  # [F]
        k = k.view(1, 1, 1, 1, F).expand(B, W, H, D, F)
        
        # Calculate diagonal derivative terms D (simplified approximation)
        # In practice, this would be computed from the specific source term formulations
        D = torch.abs(stot) / (torch.abs(N_new) + 1e-8)  # Approximate diagonal derivative
        
        # Dynamic time stepping loop
        remaining_time = torch.full((B, W, H), dt_global, device=device)
        
        for substep in range(max_substeps):
            # Check if any points need further integration
            active_mask = remaining_time > 1e-6
            if not active_mask.any():
                break
            
            # Calculate parametric change limit ΔNp (Eq. 3.67)
            # ΔNp = Xp * (α/π) * (2π)^4 / g^2 * 1/σk^3
            sigma_k = omega.view(1, 1, 1, 1, F).expand(B, W, H, D, F)
            delta_Np = self.xp * (self.alpha / torch.pi) * (2*torch.pi)**4 / g**2 * 1.0 / (sigma_k * k**3)
            delta_Np = torch.clamp(delta_Np, min=1e-12)
            
            # Calculate relative change limit ΔNr (Eq. 3.68)
            N_filter = torch.clamp(N_new, min=1e-12)
            N_max = torch.max(N_new.view(B, W, H, -1), dim=-1)[0]  # Max over D,F dimensions
            N_filter_level = torch.maximum(
                delta_Np.max(dim=-1)[0].max(dim=-1)[0],  # max over frequencies and directions
                self.xf * N_max.unsqueeze(-1).unsqueeze(-1)
            )
            delta_Nr = self.xr * torch.maximum(N_new, N_filter_level.unsqueeze(-1).unsqueeze(-1))
            
            # Maximum change ΔNm (Eq. 3.66)
            delta_Nm = torch.minimum(delta_Np, delta_Nr)
            
            # Calculate dynamic time step (Eq. 3.62)
            S_abs = torch.abs(stot) + 1e-12
            dt_dynamic = delta_Nm / S_abs
            
            # Apply epsilon correction for semi-implicit scheme
            dt_dynamic = dt_dynamic / (1 + self.epsilon * D * dt_dynamic + 1e-12)
            
            # Take minimum over all spectral components for each grid point
            dt_dynamic = torch.min(dt_dynamic.view(B, W, H, -1), dim=-1)[0]  # [B, W, H]
            
            # Apply minimum time step constraint (Eq. 3.63)
            dt_dynamic = torch.maximum(dt_dynamic, torch.full_like(dt_dynamic, self.dt_min))
            
            # Ensure we don't exceed remaining time (Eq. 3.64)
            dt_dynamic = torch.minimum(dt_dynamic, remaining_time)
            
            # Expand dt_dynamic to match spectral dimensions
            dt_expanded = dt_dynamic.unsqueeze(-1).unsqueeze(-1).expand(B, W, H, D, F)
            
            # Semi-implicit update (Eq. 3.65)
            denominator = 1 - self.epsilon * D * dt_expanded
            denominator = torch.clamp(denominator, min=1e-8)  # Avoid division by zero
            
            delta_N = stot * dt_expanded / denominator
            N_new = torch.clamp(N_new + delta_N, min=0.0)  # Ensure non-negative
            
            # Update remaining time
            remaining_time = remaining_time - dt_dynamic
            
            # Optional: Add limiter to prevent unrealistic values
            # This is a simplified version of the parametric limiter
            mask_large = delta_N.abs() > delta_Np
            N_new = torch.where(mask_large, 
                               N_new - delta_N + torch.sign(delta_N) * delta_Np,
                               N_new)
        
        return N_new