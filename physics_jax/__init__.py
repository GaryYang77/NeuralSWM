# -*- coding: utf-8 -*-
"""Physics core for NeuralWave JAX - pure JAX functions, no neural network dependencies."""

from .flux import calculate_flux, first_order_flux, get_stencils, quickest_flux, theta_flux, wavenumber_flux
from .physics import calculate_depth_dispersion_derivative, compute_group_velocity, solve_wavenumber
from .tendencies import (
	k_tendency,
	neural_k_tendency,
	neural_k_transport_velocity,
	neural_theta_tendency,
	neural_theta_transport_velocity,
	theta_tendency,
	theta_transport_velocity,
	wavenumber_transport_velocity,
	x_tendency,
	y_tendency,
)

__all__ = [
	"calculate_depth_dispersion_derivative",
	"calculate_flux",
	"compute_group_velocity",
	"first_order_flux",
	"get_stencils",
	"k_tendency",
	"neural_k_tendency",
	"neural_k_transport_velocity",
	"neural_theta_tendency",
	"neural_theta_transport_velocity",
	"quickest_flux",
	"solve_wavenumber",
	"theta_tendency",
	"theta_flux",
	"theta_transport_velocity",
	"wavenumber_transport_velocity",
	"wavenumber_flux",
	"x_tendency",
	"y_tendency",
]
