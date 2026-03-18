# -*- coding: utf-8 -*-
"""
Type aliases for physics_jax module.

JAX equivalent of waden_hpc/wavetypings.py.
All torch.Tensor types are replaced with jax.Array (jnp.ndarray).
Variable names and shape conventions are kept identical to the PyTorch version.
"""

import jax
import jax.numpy as jnp
from typing import Tuple, Dict, Callable, Union
from jaxtyping import Float, Int, Bool, Array


# =============================================================================
# Core Spectral Field Types
# =============================================================================

# Primary spectral field: [B, H, W, D, F]
#   B = batch, H = lat points, W = lon points, D = directions, F = frequencies
FieldSpectra = Float[Array, "B H W D F"]

# Station/masked spectra: [B, N, D, F] where N = masked(H*W)
StationSpectra = Float[Array, "B N D F"]

# Group velocity: same shape as FieldSpectra [B, H, W, D, F]
GroupVelocity = Float[Array, "B H W D F"]

# Valid mask: [B, H, W], includes boundary and land/sea mask
ValidMask = Float[Array, "B H W"]

# Sea mask: [B, H, W], 1 for sea, 0 for land
SeaMask = Float[Array, "B H W"]

# Boundary condition spectra: [B, H, W, D, F]
BoundaryCondition = Float[Array, "B H W D F"]

# Source/sink terms: [B, H, W, D, F]
StotSpectra = Float[Array, "B H W D F"]


# =============================================================================
# Coordinate Types
# =============================================================================

SpatialCoords = Tuple[jax.Array, jax.Array]   # (lon, lat)
SpectraCoords = Tuple[jax.Array, jax.Array]   # (freqs, wavenumbers)

Lon = Float[Array, "Nlon"]           # Longitude array
Lat = Float[Array, "Nlat"]           # Latitude array
Theta = Float[Array, "Ntheta"]       # Direction array (radians)
Freqs = Float[Array, "Nfreq"]        # Frequency array
Wavenumbers = Float[Array, "..."]    # Wavenumber array (shape varies)
Depth = Float[Array, "B H W 1 1"]   # Water depth


# =============================================================================
# Dictionary Types
# =============================================================================

# Environment data: wind (unnormed, std, mean, ...), bathymetry, time, etc.
EnvironmentDataDict = Dict[str, jax.Array]

# Metadata: baseinfo from gin configs (gravity, dt_global, wavenum, Cg, etc.)
MetadataDict = Dict[str, Union[jax.Array, float, int, str, bool]]

LossDict = Dict[str, jax.Array]
MetricsDict = Dict[str, float]


# =============================================================================
# Functional Types
# =============================================================================

FluxCalculator = Callable[..., Tuple[jax.Array, jax.Array]]
BoundaryUpdater = Callable[[jax.Array], jax.Array]
TendencyCalculator = Callable[..., jax.Array]
