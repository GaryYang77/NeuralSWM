# -*- coding: utf-8 -*-
"""
Type aliases for neuralwave_jax module.

Extends physics_jax.typing with neural-network-specific types.
Re-exports all physics types for convenience.
"""

# Re-export all physics types
from physics_jax.typing import (
    FieldSpectra,
    StationSpectra,
    GroupVelocity,
    ValidMask,
    SeaMask,
    BoundaryCondition,
    StotSpectra,
    SpatialCoords,
    SpectraCoords,
    Lon, Lat, Theta, Freqs, Wavenumbers, Depth,
    EnvironmentDataDict,
    MetadataDict,
    LossDict,
    MetricsDict,
    FluxCalculator,
    BoundaryUpdater,
    TendencyCalculator,
)

import jax
from typing import Dict, Callable, Any
from jaxtyping import Float, Array


# =============================================================================
# Neural Network Specific Types
# =============================================================================

# Network input/output for MLP parameterization
# Flattened spatial points: [N, C] where N = B*H*W, C = feature channels
MLPInput = Float[Array, "N C"]
MLPOutput = Float[Array, "N C_out"]

# UNet input/output: [B, C, H, W] (channel-first for conv layers)
UNetInput = Float[Array, "B C H W"]
UNetOutput = Float[Array, "B C_out H W"]

# Feature embedding output: [N, C, D, F]
EmbeddingOutput = Float[Array, "N C D F"]

# Configuration type
ConfigDict = Dict[str, Any]
