# -*- coding: utf-8 -*-
"""Physics core for NeuralWave JAX - pure JAX functions, no neural network dependencies."""

from .flux import calculate_flux, first_order_flux, get_stencils, quickest_flux, theta_flux, wavenumber_flux
from .physics import calculate_depth_dispersion_derivative, compute_group_velocity, solve_wavenumber

__all__ = [
	"calculate_depth_dispersion_derivative",
	"calculate_flux",
	"compute_group_velocity",
	"first_order_flux",
	"get_stencils",
	"quickest_flux",
	"solve_wavenumber",
	"theta_flux",
	"wavenumber_flux",
]
