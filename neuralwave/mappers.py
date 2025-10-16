# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""

import torch
from typing import Dict, Any, Optional
from torch import nn
import gin

import waden_hpc.wavetypings as wavetypings

# Mapper是基于粗谱网格来学习复杂的细谱网格过程的关键模块
# 我希望有两个关键作用的Mapper：
# 1. 能够从当前的谱网格分辨率中，提取出足够精细丰富的谱信息。
# 2. 能够将提取出的精细谱信息，作用在原本的谱网格上，提升谱的表达能力。
# 和几个次要作用的Mapper：
# 1. 能够将实际的谱数据，映射到理想的model空间中。

@gin.register
class BaseSpecMapper(nn.Module):
    """
    Base class for wave spectra mappers.
    This class serves as a no-op mapper, passing the input spectra through unchanged.
    """
    
    def __init__(self):
        super().__init__()

    def forward(
        self, 
        spectra_valid: wavetypings.StationSpectra, 
        environdata: wavetypings.EnvironmentDataDict
    ) -> wavetypings.FieldSpectra:
        """
        Apply the mapper to the input wave spectra.
        
        Args:
            spectra: Input wave spectra [B, <mask(H*W)>, D, F]
            environdata: Optional environdata (e.g., wind, bathymetry)
        
        Returns:
            spectra: Mapped wave spectra [B, <mask(H*W)>, D, F]
        """
        return spectra_valid

@gin.register
class BaseSpatialMapper(nn.Module):
    """
    Base class for spatial mappers.
    This class serves as a no-op mapper, passing the input spectra through unchanged.
    """
    
    def __init__(self):
        super().__init__()

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra,
        environdata: wavetypings.EnvironmentDataDict = None,
        mask: Optional[wavetypings.ValidMask] = None
    ) -> wavetypings.FieldSpectra:
        """
        Apply the spatial mapper to the input wave spectra.
        
        Args:
            spectra: Input wave spectra [B, <mask(H*W)>, D, F]
        
        Returns:
            spectra: Mapped wave spectra [B, <mask(H*W)>, D, F]
        """
        return spectra