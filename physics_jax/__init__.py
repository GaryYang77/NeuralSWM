# -*- coding: utf-8 -*-
"""Physics core for NeuralWave JAX - pure JAX functions, no neural network dependencies."""

from .boundary import (
	apply_boundary_condition,
	identity_boundary_update,
	update_absorb_boundary,
	update_absorb_boundary_global,
	update_close_boundary,
	update_period_boundary,
	update_simple_boundary,
)
from .flux import calculate_flux, first_order_flux, get_stencils, quickest_flux, theta_flux, wavenumber_flux
from .gse_alleviation import GSESpatialAveraging
from .integrator import CHECKPOINT_NONE, CHECKPOINT_PER_PHASE, CHECKPOINT_PER_STEP, model_advance, simple_stot_integrator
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
	"CHECKPOINT_NONE",
	"CHECKPOINT_PER_PHASE",
	"CHECKPOINT_PER_STEP",
	"calculate_depth_dispersion_derivative",
	"calculate_flux",
	"compute_group_velocity",
	"apply_boundary_condition",
	"identity_boundary_update",
	"first_order_flux",
	"get_stencils",
	"GSESpatialAveraging",
	"k_tendency",
	"model_advance",
	"neural_k_tendency",
	"neural_k_transport_velocity",
	"neural_theta_tendency",
	"neural_theta_transport_velocity",
	"quickest_flux",
	"solve_wavenumber",
	"simple_stot_integrator",
	"theta_tendency",
	"theta_flux",
	"theta_transport_velocity",
	"update_absorb_boundary",
	"update_absorb_boundary_global",
	"update_close_boundary",
	"update_period_boundary",
	"update_simple_boundary",
	"wavenumber_transport_velocity",
	"wavenumber_flux",
	"x_tendency",
	"y_tendency",
]
