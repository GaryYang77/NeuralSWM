# -*- coding: utf-8 -*-
"""Pure JAX tendency calculations for NeuralWave."""

from typing import Callable, Optional

import gin
import jax
import jax.numpy as jnp

from .flux import get_stencils, quickest_flux, wavenumber_flux
from .physics import calculate_depth_dispersion_derivative


ArrayFn = Callable[..., jax.Array]
FluxFn = Callable[..., tuple[jax.Array, jax.Array]]


def _as_array(value, dtype=None):
    array = jnp.asarray(value)
    if dtype is not None:
        array = array.astype(dtype)
    return array


def _broadcast_like(value, reference: jax.Array) -> jax.Array:
    return jnp.broadcast_to(_as_array(value, reference.dtype), reference.shape)


def _nan_safe(value: jax.Array) -> jax.Array:
    return jnp.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _safe_divisor(value, dtype, eps: float) -> jax.Array:
    return jnp.clip(_as_array(value, dtype=dtype), min=eps)


def _broadcast_metadata_fields(spectra: jax.Array, metadata: dict):
    return {
        "Cg": _broadcast_like(metadata["Cg"], spectra),
        "wavenum": _broadcast_like(metadata["wavenum"], spectra),
        "sinTheta": _broadcast_like(metadata["sinTheta"], spectra),
        "cosTheta": _broadcast_like(metadata["cosTheta"], spectra),
    }


def _coordinate_type(metadata: dict) -> str:
    coordinate_type = metadata["coordinate_type"]
    if coordinate_type not in {"Spherical", "Cartesian"}:
        raise ValueError("coordinate_type should be Spherical or Cartesian.")
    return coordinate_type


def _depth_gradients_like_spectra(
    spectra: jax.Array,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
):
    del depth
    return (
        _broadcast_like(DdDx, spectra),
        _broadcast_like(DdDy, spectra),
    )


@gin.register
def x_tendency(
    spectra: jax.Array,
    dt: float,
    metadata: dict,
    land_mask: Optional[jax.Array] = None,
    flux_fn: FluxFn = quickest_flux,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate the x-direction propagation tendency."""
    coordinate_type = _coordinate_type(metadata)
    fields = _broadcast_metadata_fields(spectra, metadata)
    spec = _nan_safe(_broadcast_like(metadata["FACHFA"], spectra) * spectra)

    if metadata.get("FULCR", False):
        raise NotImplementedError("Current handling is not implemented yet.")

    if coordinate_type == "Spherical":
        dxgrid = _as_array(metadata["Dlon"], dtype=spectra.dtype) * (
            _as_array(metadata["r_earth"], dtype=spectra.dtype)
            * _as_array(metadata["cosLAT"], dtype=spectra.dtype)
        )
    else:
        dxgrid = _as_array(metadata["Dlon"], dtype=spectra.dtype)

    lamda = _broadcast_like(metadata["FACVX"], spectra) * fields["Cg"] * fields["sinTheta"]
    fln_negx, fln_posx = flux_fn(
        N=spec,
        Cg=lamda,
        land_mask=land_mask,
        Dgrid=dxgrid,
        target_dim=1,
        dt=dt,
    )
    return (fln_negx - fln_posx) / _safe_divisor(dxgrid, spectra.dtype, eps)


@gin.register
def y_tendency(
    spectra: jax.Array,
    dt: float,
    metadata: dict,
    land_mask: Optional[jax.Array] = None,
    flux_fn: FluxFn = quickest_flux,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate the y-direction propagation tendency."""
    coordinate_type = _coordinate_type(metadata)
    fields = _broadcast_metadata_fields(spectra, metadata)

    if coordinate_type == "Spherical":
        spec = _broadcast_like(metadata["FACHFA"], spectra) * spectra
        spec = spec / _safe_divisor(metadata["cosLAT"], spectra.dtype, eps)
        dygrid = _as_array(metadata["Dlat"], dtype=spectra.dtype) * _as_array(
            metadata["r_earth"], dtype=spectra.dtype
        )
        phi = (
            _broadcast_like(metadata["FACVY"], spectra)
            * fields["Cg"]
            * fields["cosTheta"]
            * _broadcast_like(metadata["cosLAT"], spectra)
        )
    else:
        spec = _broadcast_like(metadata["FACHFA"], spectra) * spectra
        dygrid = _as_array(metadata["Dlat"], dtype=spectra.dtype)
        phi = _broadcast_like(metadata["FACVY"], spectra) * fields["Cg"] * fields["cosTheta"]

    spec = _nan_safe(spec)
    fln_negy, fln_posy = flux_fn(
        N=spec,
        Cg=phi,
        land_mask=land_mask,
        Dgrid=dygrid,
        target_dim=2,
        dt=dt,
    )
    return (fln_negy - fln_posy) / _safe_divisor(dygrid, spectra.dtype, eps)


@gin.register
def theta_transport_velocity(
    spectra: jax.Array,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate the theta-direction transport velocity VCTH."""
    del spectra
    coordinate_type = _coordinate_type(metadata)
    DdDx_full, DdDy_full = _depth_gradients_like_spectra(metadata["Cg"], depth, DdDx, DdDy)
    Cg = _as_array(metadata["Cg"])
    wavenum = _as_array(metadata["wavenum"])
    sinTheta = _as_array(metadata["sinTheta"])
    cosTheta = _as_array(metadata["cosTheta"])

    DsDd = dsdd_fn(Cg, wavenum, metadata["freq"], depth, eps=eps)
    safe_wavenum = jnp.clip(wavenum, min=eps)
    VCTH = -_as_array(metadata["FACTH"], dtype=Cg.dtype) * (1.0 / safe_wavenum) * (
        DsDd * (cosTheta * DdDx_full - sinTheta * DdDy_full)
    )
    VCTH = _nan_safe(VCTH)

    if coordinate_type == "Spherical":
        cgt = _as_array(metadata["FDG"], dtype=Cg.dtype) * (
            Cg * jnp.tan(_as_array(metadata["lat"], dtype=Cg.dtype)) * cosTheta
        ) / _as_array(metadata["r_earth"], dtype=Cg.dtype)
        VCTH = VCTH - _nan_safe(cgt)

    return VCTH


@gin.register
def theta_tendency(
    spectra: jax.Array,
    dt: float,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    flux_fn: FluxFn = quickest_flux,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate the theta-direction tendency on interior grid points."""
    fields = _broadcast_metadata_fields(spectra, metadata)
    metadata_full = dict(metadata)
    metadata_full.update(fields)
    VCTH = theta_transport_velocity(spectra, metadata_full, depth, DdDx, DdDy, dsdd_fn=dsdd_fn, eps=eps)
    fln_negth, fln_posth = flux_fn(
        N=spectra,
        Cg=VCTH,
        Dgrid=metadata["DTH"],
        target_dim=3,
        dt=dt,
    )
    theta_pro = (fln_negth - fln_posth) / _safe_divisor(metadata["DTH"], spectra.dtype, eps)
    return theta_pro[:, 1:-1, 1:-1, :, :]


@gin.register
def wavenumber_transport_velocity(
    spectra: jax.Array,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate the wavenumber-direction transport velocity VCWN."""
    del spectra
    DdDx_full, DdDy_full = _depth_gradients_like_spectra(metadata["Cg"], depth, DdDx, DdDy)
    Cg = _as_array(metadata["Cg"])
    wavenum = _as_array(metadata["wavenum"])
    sinTheta = _as_array(metadata["sinTheta"])
    cosTheta = _as_array(metadata["cosTheta"])

    DsDd = dsdd_fn(Cg, wavenum, metadata["freq"], depth, eps=eps)
    safe_Cg = jnp.clip(Cg, min=eps)
    VCWN = -_as_array(metadata["FACK"], dtype=Cg.dtype) * (1.0 / safe_Cg) * DsDd * (
        sinTheta * DdDx_full + cosTheta * DdDy_full
    )
    return _nan_safe(VCWN)


@gin.register
def k_tendency(
    spectra: jax.Array,
    dt: float,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    flux_fn: FluxFn = wavenumber_flux,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate the wavenumber-direction tendency on interior grid points."""
    fields = _broadcast_metadata_fields(spectra, metadata)
    metadata_full = dict(metadata)
    metadata_full.update(fields)
    VCWN = wavenumber_transport_velocity(spectra, metadata_full, depth, DdDx, DdDy, dsdd_fn=dsdd_fn, eps=eps)
    wavenum = metadata_full["wavenum"]
    fln_negk, fln_posk = flux_fn(
        N=spectra,
        Cg=VCWN,
        wavenum=wavenum,
        target_dim=4,
        land_mask=depth > 0,
        khf=metadata.get("khf", jnp.max(wavenum)),
        dt=dt,
        m=metadata.get("m", 5.0),
    )
    wavenum_pro = _nan_safe(fln_negk - fln_posk)
    return wavenum_pro[:, 1:-1, 1:-1, :, :]


def _neural_inputs(
    spectra: jax.Array,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    dsdd_fn: ArrayFn,
    eps: float,
):
    del spectra
    wavenum = _as_array(metadata["wavenum"])
    Cg = _as_array(metadata["Cg"])
    DdDx_full, DdDy_full = _depth_gradients_like_spectra(wavenum, depth, DdDx, DdDy)
    DsDd = dsdd_fn(Cg, wavenum, metadata["freq"], depth, eps=eps)
    safe_wavenum = jnp.clip(wavenum, min=eps)
    b, h, w, d, f = safe_wavenum.shape
    inputs = jnp.concatenate(
        [
            (safe_wavenum * DdDx_full).reshape(b * h * w, d * f),
            (safe_wavenum * DdDy_full).reshape(b * h * w, d * f),
            DsDd.reshape(b * h * w, d * f),
        ],
        axis=-1,
    )
    return inputs, {
        "wavenum": wavenum,
        "Cg": Cg,
        "sinTheta": _as_array(metadata["sinTheta"]),
        "cosTheta": _as_array(metadata["cosTheta"]),
    }, (b, h, w, d, f)


@gin.register
def neural_theta_transport_velocity(
    spectra: jax.Array,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    network_fn: ArrayFn,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate neural theta transport velocity from a pure network function."""
    inputs, fields, shape = _neural_inputs(spectra, metadata, depth, DdDx, DdDy, dsdd_fn, eps)
    b, h, w, d, f = shape
    hat_A = jnp.asarray(network_fn(inputs)).reshape(b, h, w, d, f, 2)
    VCTH = hat_A[..., 0] * fields["cosTheta"] - hat_A[..., 1] * fields["sinTheta"]
    return jnp.tanh(VCTH)


@gin.register
def neural_k_transport_velocity(
    spectra: jax.Array,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    network_fn: ArrayFn,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate neural wavenumber transport velocity from a pure network function."""
    inputs, fields, shape = _neural_inputs(spectra, metadata, depth, DdDx, DdDy, dsdd_fn, eps)
    b, h, w, d, f = shape
    hat_A = jnp.asarray(network_fn(inputs)).reshape(b, h, w, d, f, 2)
    VCWN = hat_A[..., 0] * fields["cosTheta"] + hat_A[..., 1] * fields["sinTheta"]
    return jnp.tanh(VCWN)


def _first_order_tendency(
    spectra: jax.Array,
    transport_velocity: jax.Array,
    dt: float,
    target_dim: int,
    mode: str,
) -> jax.Array:
    N_im1, N_i = get_stencils(spectra, target_dim=target_dim, pad_left=1, pad_right=0, mode=mode)
    is_positive = transport_velocity >= 0
    N_upwind = jnp.where(is_positive, N_im1, N_i)
    dt_array = jnp.asarray(dt, dtype=spectra.dtype)
    safe_dt = jnp.where(dt_array == 0, jnp.asarray(3600.0, dtype=spectra.dtype), dt_array)
    fln_neg = transport_velocity * N_upwind / safe_dt
    fln_pos = get_stencils(fln_neg, target_dim=target_dim, pad_left=0, pad_right=1, mode=mode)[1]
    return fln_neg - fln_pos


@gin.register
def neural_theta_tendency(
    spectra: jax.Array,
    dt: float,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    network_fn: ArrayFn,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate neural theta tendency using first-order upwind flux."""
    del eps
    velocity = neural_theta_transport_velocity(
        spectra,
        metadata,
        depth,
        DdDx,
        DdDy,
        network_fn=network_fn,
        dsdd_fn=dsdd_fn,
    )
    theta_pro = _first_order_tendency(spectra, velocity, dt=dt, target_dim=3, mode="circular")
    return theta_pro[:, 1:-1, 1:-1, :, :]


@gin.register
def neural_k_tendency(
    spectra: jax.Array,
    dt: float,
    metadata: dict,
    depth: jax.Array,
    DdDx: jax.Array,
    DdDy: jax.Array,
    network_fn: ArrayFn,
    dsdd_fn: ArrayFn = calculate_depth_dispersion_derivative,
    eps: float = 1e-9,
) -> jax.Array:
    """Calculate neural wavenumber tendency using first-order upwind flux."""
    del eps
    velocity = neural_k_transport_velocity(
        spectra,
        metadata,
        depth,
        DdDx,
        DdDy,
        network_fn=network_fn,
        dsdd_fn=dsdd_fn,
    )
    wavenum_pro = _first_order_tendency(spectra, velocity, dt=dt, target_dim=4, mode="replicate")
    return wavenum_pro[:, 1:-1, 1:-1, :, :]


__all__ = [
    "k_tendency",
    "neural_k_tendency",
    "neural_k_transport_velocity",
    "neural_theta_tendency",
    "neural_theta_transport_velocity",
    "theta_tendency",
    "theta_transport_velocity",
    "wavenumber_transport_velocity",
    "x_tendency",
    "y_tendency",
]