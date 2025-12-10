# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""

import torch
from typing import Dict, Any, Optional, Literal, Tuple
from torch import nn
import torch.nn.functional as F
import gin
from abc import ABC, abstractmethod

from . import wavetypings
from . import flux_calculation
from . import physics_calculation
from networks import UNet, MLP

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
            eps: float = 1e-9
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
        eps: float = 1e-9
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
        eps: float = 1e-9
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator
        self.eps = eps
    
    def _get_VCTH(
        self,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor
    ) -> torch.Tensor:
        # Calculate depth-dependent dispersion derivative
        DsDd = self.dsdd_calculator(
            metadata['Cg'], metadata['wavenum'], metadata['freq'], depth
        )

        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        safe_wavenum = torch.clamp(metadata['wavenum'], min=self.eps)
        # VCTH = metadata['FACTH'] * (1.0 / safe_wavenum) * (DsDd * (metadata['cosTheta'] * DdDx - metadata['sinTheta'] * DdDy))
        VCTH = -metadata['FACTH'] * (1.0 / safe_wavenum) * (DsDd * (metadata['cosTheta'] * DdDx - metadata['sinTheta'] * DdDy))
        VCTH = torch.nan_to_num(VCTH, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Calculate spherical coordinate correction term
        if metadata['coordinate_type'] == 'Spherical':
            cgt = metadata['FDG'] * (metadata['Cg'] * torch.tan(metadata['lat']) * metadata['cosTheta']) / metadata['r_earth']
            cgt = torch.nan_to_num(cgt, nan=0.0, posinf=0.0, neginf=0.0)
            VCTH = VCTH - cgt
        
        return VCTH

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        # Calculate VCTH
        VCTH = self._get_VCTH(metadata, depth, DdDx, DdDy)
        
        # Calculate flux along theta-axis (target_dim=3)
        FLN_negth, FLN_posth = self.flux_calculator.calculate_flux(
            N=spectra, Cg=VCTH, Dgrid=metadata['DTH'], target_dim=3, dt=dt
        )
        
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
        flux_calculator: flux_calculation.QuickestFlux,
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative,
        eps: float = 1e-9
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator
        self.eps = eps
    
    def _get_VCWN(
        self,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor
    ) -> torch.Tensor:
        # Calculate depth-dependent dispersion derivative
        DsDd = self.dsdd_calculator(
            metadata['Cg'], metadata['wavenum'], metadata['freq'], depth
        )

        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        safe_Cg = torch.clamp(metadata['Cg'], min=self.eps)
        VCWN = -1.0 * metadata['FACK'] * (1.0 / safe_Cg) * DsDd * (metadata['sinTheta'] * DdDx + metadata['cosTheta'] * DdDy)
        VCWN = torch.nan_to_num(VCWN, nan=0.0, posinf=0.0, neginf=0.0)
        
        return VCWN

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        # Calculate VCWN
        VCWN = self._get_VCWN(metadata, depth, DdDx, DdDy)
        
        # Calculate flux using wavenumber-specific scheme (target_dim=4)
        FLN_negK, FLN_posK = self.flux_calculator.calculate_flux(
            N=spectra, Cg=VCWN, wavenum=metadata['wavenum'], target_dim=4, land_mask=depth>0,   # add land_mask to debug
            khf=metadata.get('khf', metadata['wavenum'].max()), dt=dt, m=metadata.get('m', 5.0)
        )
        
        wavenumPro = FLN_negK - FLN_posK
        wavenumPro = torch.nan_to_num(wavenumPro, nan=0.0, posinf=0.0, neginf=0.0)
        
        return wavenumPro[:,1:-1,1:-1,:,:]

@gin.register
class NeuralThetaTendency(ThetaTendency):
    """
    Class for calculating propagation of wave spectra along the theta-axis (direction).
    Using Neural Network to estimate VCTH.
    Refactored to be compiler-friendly.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux,
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative,
        network: Optional[nn.Module] = None,
        num_intra_batch_block: Optional[int] = None,
        eps: float = 1e-9
    ):
        super().__init__(flux_calculator, dsdd_calculator, eps)
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator
        self.network = nn.Sequential(
            nn.Linear(90, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 60)
        ) if network is None else network
        self.num_intra_batch_block = num_intra_batch_block
        self.eps = eps
    
    def _get_VCTH(
        self,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor
    ) -> torch.Tensor:
        # Calculate depth-dependent dispersion derivative
        DsDd = self.dsdd_calculator(
            metadata['Cg'], metadata['wavenum'], metadata['freq'], depth
        )

        # Handle current effects if needed
        if metadata.get('FULCR', False):    
            pass  # Current handling implementation can be added here
        
        safe_wavenum = torch.clamp(metadata['wavenum'], min=self.eps)
        b, h, w, d, f = safe_wavenum.shape
        inputs = torch.cat([
            (safe_wavenum * DdDx).view(b*h*w, d*f),
            (safe_wavenum * DdDy).view(b*h*w, d*f),
            DsDd.view(b*h*w, d*f)
        ], dim=-1)  # [b*h*w, d*f*3]
        # 支持分块推理，保持向后兼容
        if self.num_intra_batch_block is None or self.num_intra_batch_block <= 1:
            hat_A = self.network(inputs)
        else:
            n_points = inputs.shape[0]
            blocks = int(self.num_intra_batch_block)
            block_size = (n_points + blocks - 1) // blocks
            out_chunks = []
            for start in range(0, n_points, block_size):
                end = min(start + block_size, n_points)
                out_chunks.append(self.network(inputs[start:end]))
            hat_A = torch.cat(out_chunks, dim=0)
        hat_A = hat_A.view(b, h, w, d, f, 2)
        VCTH = hat_A[...,0] * metadata['cosTheta'] - hat_A[...,1] * metadata['sinTheta']
        # VCTH = torch.nan_to_num(VCTH, nan=0.0, posinf=0.0, neginf=0.0)
        
        VCTH_per = F.tanh(VCTH)   # VCTH_per -> [-1,1]
        return VCTH_per
    
    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        # Calculate VCTH
        Cg_b_th = self._get_VCTH(metadata, depth, DdDx, DdDy)
        
        # Use FirstOrder Flux Directly.
        N_im1, N_i = flux_calculation.get_stencils(spectra, target_dim=3, pad_left=1, pad_right=0, mode='circular')
        is_positive = Cg_b_th >= 0
        N_upwind = torch.where(is_positive, N_im1, N_i)
        FLN_negth = Cg_b_th * N_upwind / dt if dt else Cg_b_th * N_upwind / 3600

        # FLN_plus is the i+1 view of FLN_minus
        FLN_posth = flux_calculation.get_stencils(FLN_negth, target_dim=3, pad_left=0, pad_right=1, mode='circular')[1]
        
        # safe_DTH = torch.clamp(metadata['DTH'], min=self.eps)
        # thetaPro = (FLN_negth - FLN_posth) / safe_DTH
        thetaPro = FLN_negth - FLN_posth
        
        # Verify conservation (periodic boundary condition)
        dis_cir = FLN_posth[:,:,:,-1].sum().round(decimals=6) - FLN_negth[:,:,:,0].sum().round(decimals=6)
        jdg = dis_cir / FLN_negth[:,:,:,0].sum().round(decimals=6)
        # assert jdg < 1e-3, \
        #     f'jdg = {jdg}, \nFLN_posth[:,:,:,-1].sum() = {FLN_posth[:,:,:,-1].sum()}, \nFLN_negth[:,:,:,0].sum() = {FLN_negth[:,:,:,0].sum()}'

        return thetaPro[:,1:-1,1:-1,:,:]

@gin.register
class NeuralKTendency(KTendency):
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux,
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative,
        network: Optional[nn.Module] = None,
        num_intra_batch_block: Optional[int] = None,
        eps: float = 1e-9
    ):
        super().__init__(flux_calculator, dsdd_calculator, eps)
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator
        self.network = nn.Sequential(
            nn.Linear(90, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 60)
        ) if network is None else network
        self.num_intra_batch_block = num_intra_batch_block
        self.eps = eps
    
    def _get_VCWN(
        self,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor
    ) -> torch.Tensor:
        """思路与NeuralThetaTendency一致"""
        # Calculate depth-dependent dispersion derivative
        DsDd = self.dsdd_calculator(
            metadata['Cg'], metadata['wavenum'], metadata['freq'], depth
        )

        # Handle current effects if needed
        if metadata.get('FULCR', False):    
            pass  # Current handling implementation can be added here
        
        safe_wavenum = torch.clamp(metadata['wavenum'], min=self.eps)
        b, h, w, d, f = safe_wavenum.shape
        inputs = torch.cat([
            (safe_wavenum * DdDx).view(b*h*w, d*f),
            (safe_wavenum * DdDy).view(b*h*w, d*f),
            DsDd.view(b*h*w, d*f)
        ], dim=-1)  # [b*h*w, d*f*3]
        # 支持分块推理，保持向后兼容
        if self.num_intra_batch_block is None or self.num_intra_batch_block <= 1:
            hat_A = self.network(inputs)
        else:
            n_points = inputs.shape[0]
            blocks = int(self.num_intra_batch_block)
            block_size = (n_points + blocks - 1) // blocks
            out_chunks = []
            for start in range(0, n_points, block_size):
                end = min(start + block_size, n_points)
                out_chunks.append(self.network(inputs[start:end]))
            hat_A = torch.cat(out_chunks, dim=0)
        hat_A = hat_A.view(b, h, w, d, f, 2)
        VCWN = hat_A[...,0] * metadata['cosTheta'] + hat_A[...,1] * metadata['sinTheta']
        # VCWN = torch.nan_to_num(VCWN, nan=0.0, posinf=0.0, neginf=0.0)

        VCWN_per = F.tanh(VCWN)   # VCWN_per -> [-1,1]
        return VCWN_per
    
    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        # Calculate VCWN
        Cg_b_k = self._get_VCWN(metadata, depth, DdDx, DdDy)

        # Use FirstOrder Flux Directly.
        N_im1, N_i = flux_calculation.get_stencils(spectra, target_dim=4, pad_left=1, pad_right=0, mode='replicate')
        is_positive = Cg_b_k >= 0
        N_upwind = torch.where(is_positive, N_im1, N_i)
        FLN_negK = Cg_b_k * N_upwind / dt if dt else Cg_b_k * N_upwind / 3600

        # FLN_plus is the i+1 view of FLN_minus
        FLN_posK = flux_calculation.get_stencils(FLN_negK, target_dim=4, pad_left=0, pad_right=1, mode='replicate')[1]
        
        wavenumPro = FLN_negK - FLN_posK
        # wavenumPro = torch.nan_to_num(wavenumPro, nan=0.0, posinf=0.0, neginf=0.0)
        
        return wavenumPro[:,1:-1,1:-1,:,:]