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
    
    This class implements the spatial propagation of wave spectra along the x-axis using third-order schemes.
    It can handle both spherical and Cartesian coordinates.
    """
    
    def __init__(
            self,
            flux_calculator: flux_calculation.QuickestFlux
    ):
        super().__init__()
        self.flux_calculator = flux_calculator

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        land_mask: Optional[torch.Tensor] = None,
    ) -> wavetypings.FieldSpectra:
        """
        Calculate the propagation of the wave field along the x-axis.
        
        Args:
            spectra: Input wave spectra [B, W, H, D, F]
            Cg: Group velocity
            dt: Time step
            metadata: Dictionary containing grid info and constants
            land_mask: Land mask (1==sea, 0==land)
            flux_scheme: Flux calculation scheme
            
        Returns:
            Propagated wave spectra along the x-axis
        """
        # Prepare spectral data
        if metadata['coordinate_type'] == 'Spherical':
            spec = metadata['FACHFA'] * spectra.clone() / metadata['cosLAT']
            dxgrid = metadata['Dlon'] * (metadata['r_earth'] * metadata['cosLAT'])
            lamda = metadata['FACVX'] * metadata['Cg'] * metadata['sinTheta']
        elif metadata['coordinate_type'] == 'Cartesian':
            spec = metadata['FACHFA'] * spectra.clone()
            dxgrid = metadata['Dlon']
            lamda = metadata['FACVX'] * metadata['Cg'] * metadata['sinTheta']
        else:
            raise ValueError('coordinate_type should be Spherical or Cartesian.')
        
        # Handle NaN and inf values
        spec[torch.isnan(spectra)] = 0
        spec[torch.isinf(spectra)] = 0
        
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

    This class implements the spatial propagation of wave spectra along the y-axis using third-order schemes.
    It can handle both spherical and Cartesian coordinates.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux
    ):
        super().__init__()
        self.flux_calculator = flux_calculator

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        land_mask: Optional[torch.Tensor] = None,
    ) -> wavetypings.FieldSpectra:
        """
        Calculate the propagation of the wave field along the y-axis.
        
        Args:
            spectra: Input wave spectra [B, W, H, D, F]
            Cg: Group velocity
            dt: Time step
            metadata: Dictionary containing grid info and constants
            land_mask: Land mask (1==sea, 0==land)
            flux_scheme: Flux calculation scheme
            
        Returns:
            Propagated wave spectra along the y-axis
        """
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
        
        # Handle NaN and inf values
        spec[torch.isnan(spectra)] = 0
        spec[torch.isinf(spectra)] = 0
        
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
    
    This class implements the directional propagation of wave spectra using third-order schemes.
    It handles depth-induced refraction effects.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux,
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        """
        Calculate the propagation of the wave field along the theta-axis.
        
        Args:
            spectra: Input wave spectra [B, W, H, D, F]
            Cg: Group velocity
            dt: Time step
            metadata: Dictionary containing grid info and constants
            depth: Water depth
            DdDx, DdDy: Depth gradients
            flux_scheme: Flux calculation scheme
            
        Returns:
            Propagated wave spectra along the theta-axis
        """
        # Calculate depth-dependent dispersion derivative
        DsDd = self.dsdd_calculator(metadata['Cg'], metadata['wavenum'], metadata['freq'], depth)

        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        # Calculate theta-space velocity
        VCTH = metadata['FACTH'] * torch.pow(metadata['wavenum'], -1) * (DsDd * (metadata['cosTheta'] * DdDx - metadata['sinTheta'] * DdDy))
        VCTH[torch.isnan(VCTH)] = 0
        VCTH[torch.isinf(VCTH)] = 0
        
        # Calculate spherical coordinate correction term
        if metadata['coordinate_type'] == 'Spherical':
            cgt = metadata['FDG'] * (metadata['Cg'] * torch.tan(metadata['lat']) * metadata['cosTheta']) / metadata['r_earth']
            cgt[torch.isnan(cgt)] = 0
            cgt[torch.isinf(cgt)] = 0
            VCTH = VCTH - cgt
        
        # Calculate flux along theta-axis (target_dim=3)
        FLN_negth, FLN_posth = self.flux_calculator.calculate_flux(
            N=spectra, Cg=VCTH, Dgrid=metadata['DTH'], target_dim=3, dt=dt
        )
        
        thetaPro = (FLN_negth - FLN_posth) / metadata['DTH']
        
        # Verify conservation (periodic boundary condition)
        assert FLN_posth[:,:,:,-1].sum() == FLN_negth[:,:,:,0].sum(), \
            f'FLN_posth[:,:,:,-1].sum() = {FLN_posth[:,:,:,-1].sum()}, FLN_negth[:,:,:,0].sum() = {FLN_negth[:,:,:,0].sum()}'
        
        return thetaPro[:,1:-1,1:-1,:,:]
    
    def _calculate_depth_dispersion_derivative(
        self, 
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


@gin.register
class KTendency(BaseTendency):
    """
    Class for calculating propagation of wave spectra along the wavenumber (k) axis.
    
    This class implements the wavenumber space propagation of wave spectra using third-order schemes.
    It handles depth-induced frequency shifts.
    """
    
    def __init__(
        self,
        flux_calculator: flux_calculation.QuickestFlux,
        dsdd_calculator: physics_calculation.calculate_depth_dispersion_derivative
    ):
        super().__init__()
        self.flux_calculator = flux_calculator
        self.dsdd_calculator = dsdd_calculator

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        dt: float,
        metadata: wavetypings.MetadataDict,
        depth: torch.Tensor,
        DdDx: torch.Tensor,
        DdDy: torch.Tensor,
    ) -> wavetypings.FieldSpectra:
        """
        Calculate the propagation of the wave field along the wavenumber axis.
        
        Args:
            spectra: Input wave spectra [B, W, H, D, F]
            Cg: Group velocity
            dt: Time step
            metadata: Dictionary containing grid info and constants
            depth: Water depth
            DdDx, DdDy: Depth gradients
            flux_scheme: Flux calculation scheme (default: "wavenumber")
            
        Returns:
            Propagated wave spectra along the wavenumber axis
        """
        # Calculate depth-dependent dispersion derivative
        DsDd = self.dsdd_calculator(metadata['Cg'], metadata['wavenum'], metadata['freq'], depth)

        # Handle current effects if needed
        if metadata.get('FULCR', False):
            pass  # Current handling implementation can be added here
        
        # Calculate wavenumber-space velocity
        VCWN = -1 * metadata['FACK'] * torch.pow(metadata['Cg'], -1) * DsDd * (metadata['sinTheta'] * DdDx + metadata['cosTheta'] * DdDy)
        VAA = spectra
        
        VCWN[torch.isnan(VCWN)] = 0
        VCWN[torch.isinf(VCWN)] = 0
        
        # Calculate flux using wavenumber-specific scheme (target_dim=4)
        FLN_negK, FLN_posK = self.flux_calculator.calculate_flux(
            N=VAA, Cg=VCWN, wavenum=metadata['wavenum'], target_dim=4, 
            khf=metadata.get('khf', metadata['wavenum'].max()), dt=dt, m=metadata.get('m', 5.0)
        )
        
        wavenumPro = FLN_negK - FLN_posK
        wavenumPro[torch.isnan(wavenumPro)] = 0
        wavenumPro[torch.isinf(wavenumPro)] = 0
        
        return wavenumPro[:,1:-1,1:-1,:,:]