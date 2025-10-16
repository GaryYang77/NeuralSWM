# -*- coding: utf-8 -*-
"""
Created on Wed Jun 25 20:35:26 2025

@author: Yang
"""
from typing import Tuple, Dict, Any, Optional
import torch
from torch import nn
import gin

import waden_hpc.wavetypings as wavetypings
from neuralwave.interfaces import WaveEncoder
from neuralwave import mappers
from neuralwave import transforms

# NeuralGCM的关键是用NN基于粗网格来学习复杂的子网格过程。
# 而NeuralWave的关键是：
# 1. 用NN基于粗谱网格来学习复杂的细谱网格过程（变相解决GSE问题，在Latent中提升谱分辨率，或者提升谱表达能力） -> encoder
# 2. 用NN解决复杂的源汇项（如风场、波浪、流场等）对谱的影响过程 -> Parameterization

@gin.configurable
class BaseEncoder(WaveEncoder):
    """
    Base encoder class for encoding wave spectra to a latent representation.
    """
    
    def __init__(
        self, 
        spectra_entransform: transforms.BaseEnTransform = gin.REQUIRED,
        spectra_detransform: transforms.BaseDeTransform = gin.REQUIRED,
        spectra_mapper: mappers.BaseSpecMapper = gin.REQUIRED,
        spatial_mapper: mappers.BaseSpatialMapper = gin.REQUIRED
    ):
        super().__init__()
        self.spectra_entransform = spectra_entransform
        self.spectra_detransform = spectra_detransform
        self.spectra_mapper = spectra_mapper
        self.spatial_mapper = spatial_mapper

    def forward(
        self, 
        spectra: wavetypings.FieldSpectra, 
        environdata: wavetypings.EnvironmentDataDict,
        mask: wavetypings.ValidMask
    ) -> wavetypings.FieldSpectra:
        # [B, H, W, D, F] -> [B, <mask(H*W)>, D, F]
        spectra_valid = self.spectra_entransform(spectra, mask=mask)
        spectra_valid = self.spectra_mapper(
            spectra_valid,
            environdata=environdata
        )
        
        # [B, <mask(H*W)>, D, F] -> [B, H, W, D, F]
        spectra = self.spectra_detransform(spectra_valid, mask=mask)
        spectra = self.spatial_mapper(
            spectra,
            environdata=environdata
        )

        return spectra
