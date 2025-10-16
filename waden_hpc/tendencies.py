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
from . import physics_calculation

@gin.register
class BaseTendency(nn.Module, ABC):
    """
    Base class for wave physics calculations.
    
    This class provides a template for calculating wave spectra propagation and other physics-related operations.
    It should be inherited by specific physics calculation classes that implement the required methods.
    """
    
    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(
        self,
        spectra: wavetypings.FieldSpectra,
        Cg: torch.Tensor,
        dt: float,
        metadata: wavetypings.MetadataDict,
        **kwargs
    ) -> wavetypings.FieldSpectra:
        """
        Forward method to calculate wave spectra propagation.
        
        Args:
            spectra: Input wave spectra [B, W, H, D, F]
            Cg: Group velocity
            dt: Time step for propagation
            metadata: Dictionary containing fixed parameters and grid information
            **kwargs: Additional parameters for specific calculations
            
        Returns:
            Propagated wave spectra [B, W, H, D, F]
        """
        pass

@gin.register
class XTendency(BaseTendency):
    """
    Class for calculating propagation of wave spectra along the x-axis (longitude).
    Refactored to be compiler-friendly.
    """
    
    def __init__(
            self,
            flux_calculator: flux_calculation.QuickestFlux,
            eps: float = 1e-9 # 引入一个小的 epsilon
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.eps = eps

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        land_mask: Optional[torch.Tensor] = None,
    ) -> wavetypings.FieldSpectra:
        
        # Prepare spectral data
        if metadata['coordinate_type'] == 'Spherical':
            # 使用 clone() 避免修改原始 spectra
            spec = metadata['FACHFA'] * spectra.clone() / metadata['cosLAT']
            dxgrid = metadata['Dlon'] * (metadata['r_earth'] * metadata['cosLAT'])
            lamda = metadata['FACVX'] * metadata['Cg'] * metadata['sinTheta']
        elif metadata['coordinate_type'] == 'Cartesian':
            spec = metadata['FACHFA'] * spectra.clone()
            dxgrid = metadata['Dlon']
            lamda = metadata['FACVX'] * metadata['Cg'] * metadata['sinTheta']
        else:
            raise ValueError('coordinate_type should be Spherical or Cartesian.')
        
        # --- 关键改动: 替换原地赋值 ---
        # 使用 torch.nan_to_num 来替换所有 in-place 的 NaN/inf 处理
        spec = torch.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Handle current effects if needed
        if metadata.get('FULCR', False):
            raise NotImplementedError("Current handling is not implemented yet.")
        
        # Calculate flux and propagation along x-axis (target_dim=1)
        FLN_negx, FLN_posx = self.flux_calculator.calculate_flux(
            N=spec, Cg=lamda, land_mask=land_mask, Dgrid=dxgrid,
            target_dim=1, dt=dt
        )
        
        spatialXPro = (FLN_negx - FLN_posx) / dxgrid
        
        return spatialXPro

@gin.register
class YTendency(BaseTendency):
    """
    Class for calculating propagation of wave spectra along the y-axis (latitude).
    Refactored to be compiler-friendly.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux,
        eps: float = 1e-9 # 引入一个小的 epsilon
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.eps = eps

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        land_mask: Optional[torch.Tensor] = None,
    ) -> wavetypings.FieldSpectra:
        
        # Prepare spectral data
        if metadata['coordinate_type'] == 'Spherical':
            spec = metadata['FACHFA'] * spectra.clone() / metadata['cosLAT']
            dygrid = metadata['Dlat'] * metadata['r_earth']
            phi = metadata['FACVY'] * metadata['Cg'] * metadata['cosTheta'] * metadata['cosLAT']
        elif metadata['coordinate_type'] == 'Cartesian':
            spec = metadata['FACHFA'] * spectra.clone()
            dygrid = metadata['Dlat']
            phi = metadata['FACVY'] * metadata['Cg'] * metadata['cosTheta']
        else:
            raise ValueError('coordinate_type should be Spherical or Cartesian.')
        
        # --- 关键改动: 替换原地赋值 ---
        spec = torch.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        # Calculate flux and propagation along y-axis (target_dim=2)
        FLN_negy, FLN_posy = self.flux_calculator.calculate_flux(
            N=spec, Cg=phi, land_mask=land_mask, Dgrid=dygrid, 
            target_dim=2, dt=dt
        )
        
        spatialYPro = (FLN_negy - FLN_posy) / dygrid
        
        return spatialYPro


@gin.register
class ThetaTendency(BaseTendency):
    """
    Class for calculating propagation of wave spectra along the theta-axis (direction).
    Refactored to be compiler-friendly.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux,
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative,
        eps: float = 1e-9 # 引入一个小的 epsilon
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator
        self.eps = eps

    def _calculate_depth_dispersion_derivative(
        self, 
        Cg: torch.Tensor, 
        wavenum: torch.Tensor, 
        freq: torch.Tensor, 
        depth: torch.Tensor
    ) -> torch.Tensor:
        """
        Refactored to be compiler-friendly (out-of-place).
        """
        mk_dsdd = depth * wavenum >= 5
        
        # 使用 torch.where 代替原地赋值
        safe_depth = torch.clamp(depth, min=self.eps)
        DsDd = (Cg * wavenum - 0.5 * freq * 2 * torch.pi) / safe_depth
        
        # 使用 nan_to_num 和 clamp 代替多重原地赋值
        DsDd = torch.nan_to_num(DsDd, nan=0.0, posinf=0.0, neginf=0.0)
        DsDd = torch.where(mk_dsdd, 0.0, DsDd)
        DsDd = torch.clamp(DsDd, min=0.0)
        
        assert DsDd.min() >= 0, 'The value of DsDd should be positive. See line 1047 in w3pro1md.F90'
        
        return DsDd

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        
        # Calculate depth-dependent dispersion derivative
        DsDd = self._calculate_depth_dispersion_derivative(
            metadata['Cg'], metadata['wavenum'], metadata['freq'], depth
        )

        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        # --- 关键改动: 替换原地赋值 ---
        safe_wavenum = torch.clamp(metadata['wavenum'], min=self.eps)
        VCTH = metadata['FACTH'] * (1.0 / safe_wavenum) * (DsDd * (metadata['cosTheta'] * DdDx - metadata['sinTheta'] * DdDy))
        VCTH = torch.nan_to_num(VCTH, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Calculate spherical coordinate correction term
        if metadata['coordinate_type'] == 'Spherical':
            cgt = metadata['FDG'] * (metadata['Cg'] * torch.tan(metadata['lat']) * metadata['cosTheta']) / metadata['r_earth']
            cgt = torch.nan_to_num(cgt, nan=0.0, posinf=0.0, neginf=0.0)
            VCTH = VCTH - cgt
        
        # Calculate flux along theta-axis (target_dim=3)
        FLN_negth, FLN_posth = self.flux_calculator.calculate_flux(
            N=spectra, Cg=VCTH, Dgrid=metadata['DTH'], target_dim=3, dt=dt
        )
        
        # --- 关键改动: 安全除法 ---
        safe_DTH = torch.clamp(metadata['DTH'], min=self.eps)
        thetaPro = (FLN_negth - FLN_posth) / safe_DTH
        
        # Verify conservation (periodic boundary condition)
        assert FLN_posth[:,:,:,-1].sum() == FLN_negth[:,:,:,0].sum(), \
            f'FLN_posth[:,:,:,-1].sum() = {FLN_posth[:,:,:,-1].sum()}, FLN_negth[:,:,:,0].sum() = {FLN_negth[:,:,:,0].sum()}'

        return thetaPro[:,1:-1,1:-1,:,:]


@gin.register
class KTendency(BaseTendency):
    """
    Class for calculating propagation of wave spectra along the wavenumber (k) axis.
    Refactored to be compiler-friendly.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux, # 应该改为 WavenumberFlux
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative,
        eps: float = 1e-9 # 引入一个小的 epsilon
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator
        self.eps = eps

    # --- 关键改动: 从 ThetaTendency 继承或复制 _calculate_depth_dispersion_derivative ---
    def _calculate_depth_dispersion_derivative(
        self, 
        Cg: torch.Tensor, 
        wavenum: torch.Tensor, 
        freq: torch.Tensor, 
        depth: torch.Tensor
    ) -> torch.Tensor:
        """
        Refactored to be compiler-friendly (out-of-place).
        (Copied from ThetaTendency for modularity)
        """
        mk_dsdd = depth * wavenum >= 5
        safe_depth = torch.clamp(depth, min=self.eps)
        DsDd = (Cg * wavenum - 0.5 * freq * 2 * torch.pi) / safe_depth
        DsDd = torch.nan_to_num(DsDd, nan=0.0, posinf=0.0, neginf=0.0)
        DsDd = torch.where(mk_dsdd, 0.0, DsDd)
        DsDd = torch.clamp(DsDd, min=0.0)
        assert DsDd.min() >= 0, 'The value of DsDd should be positive.'
        return DsDd

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        
        # Calculate depth-dependent dispersion derivative
        DsDd = self._calculate_depth_dispersion_derivative(
            metadata['Cg'], metadata['wavenum'], metadata['freq'], depth
        )

        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        # --- 关键改动: 替换原地赋值和安全除法 ---
        safe_Cg = torch.clamp(metadata['Cg'], min=self.eps)
        VCWN = -1.0 * metadata['FACK'] * (1.0 / safe_Cg) * DsDd * (metadata['sinTheta'] * DdDx + metadata['cosTheta'] * DdDy)
        VAA = spectra
        
        VCWN = torch.nan_to_num(VCWN, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Calculate flux using wavenumber-specific scheme (target_dim=4)
        FLN_negK, FLN_posK = self.flux_calculator.calculate_flux(
            N=VAA, Cg=VCWN, wavenum=metadata['wavenum'], target_dim=4, 
            khf=metadata.get('khf', metadata['wavenum'].max()), dt=dt, m=metadata.get('m', 5.0)
        )
        
        wavenumPro = FLN_negK - FLN_posK
        wavenumPro = torch.nan_to_num(wavenumPro, nan=0.0, posinf=0.0, neginf=0.0)
        
        return wavenumPro[:,1:-1,1:-1,:,:]