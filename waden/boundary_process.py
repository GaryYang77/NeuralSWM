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
    vars_ = vars.clone()
    # Dimension 1 (first spatial dimension)
    vars_[:, 0, :, :, :] = vars_[:, -2, :, :, :]  # left boundary
    vars_[:, -1, :, :, :] = vars_[:, 1, :, :, :]   # right boundary
    # Dimension 2 (second spatial dimension)
    vars_[:, :, 0, :, :] = vars_[:, :, -2, :, :]   # bottom boundary
    vars_[:, :, -1, :, :] = vars_[:, :, 1, :, :]   # top boundary
    # Corner updates (using the already updated boundaries)
    vars_[:, 0, 0, :, :] = vars_[:, -2, -2, :, :]    # bottom-left
    vars_[:, -1, -1, :, :] = vars_[:, 1, 1, :, :]    # top-right
    vars_[:, 0, -1, :, :] = vars_[:, -2, 1, :, :]    # top-left
    vars_[:, -1, 0, :, :] = vars_[:, 1, -2, :, :]    # bottom-right
    return vars_


@gin.register
def update_close_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """Update the close boundary conditions using efficient vectorized operations."""
    vars_ = vars.clone()
    vars_[:,1:-1,1:-1,:,:] = vars[:,1:-1,1:-1,:,:]
    vars_[:,0,:,:,:] = vars[:,1,:,:,:]; vars_[:,-1,:,:,:] = vars[:,-2,:,:,:]
    vars_[:,:,0,:,:] = vars[:,:,1,:,:]; vars_[:,:,-1,:,:] = vars[:,:,-2,:,:]
    vars_[:,0,0,:,:] = vars[:,1,1,:,:]; vars_[:,-1,-1,:,:] = vars[:,-2,-2,:,:]
    vars_[:,0,-1,:,:] = vars[:,1,-2,:,:];vars_[:,-1,0,:,:] = vars[:,-2,1,:,:]

    return vars_

@gin.register
def update_absorb_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    """Update the absorb boundary conditions using efficient vectorized operations."""
    vars_ = torch.zeros_like(vars)
    vars_[:, 1:-1, 1:-1, :, :] = vars[:, 1:-1, 1:-1, :, :]

    return vars_

@gin.register
def update_simple_boundary(
    vars: Union[wavetypings.FieldSpectra, wavetypings.Depth]
) -> Union[wavetypings.FieldSpectra, wavetypings.Depth]:
    vars_ = torch.zeros_like(vars)
    vars_[:, 1:-1, 1:-1, :, :] = vars[:, 1:-1, 1:-1, :, :]
    vars_[:, :, 0, :, :] = vars[:, :, -2, :, :]; vars_[:, :, -1, :, :] = vars[:, :, 1, :, :]

    return vars_

@gin.register
def apply_boundary_condition(
    spectra: wavetypings.FieldSpectra,
    boundary_condition: wavetypings.BoundaryCondition,
    mask: wavetypings.ValidMask
) -> wavetypings.FieldSpectra:
    boundary_mask = boundary_condition.sum(dim=(-1, -2)) > 0
    boundary_mask = boundary_mask.unsqueeze(-1).unsqueeze(-1).expand_as(boundary_condition)
    spectra[~mask] = 0
    spectra[boundary_mask] = boundary_condition[boundary_mask]
    return spectra
