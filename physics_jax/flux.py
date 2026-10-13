# -*- coding: utf-8 -*-
"""
Flux calculations for NeuralWave JAX.

JAX equivalent of waden_hpc/flux_calculation.py.
All calculations are implemented as pure functions and are compatible with
future use from the tendency and integrator stages.
"""

from typing import Optional, Tuple

import gin
import jax
import jax.numpy as jnp


def _normalize_mode(mode: str) -> str:
    if mode == "circular":
        return "wrap"
    if mode == "replicate":
        return "edge"
    raise ValueError(f"Unsupported padding mode: {mode}")


def _expand_trailing_dims(array: jax.Array, ndim: int) -> jax.Array:
    while array.ndim < ndim:
        array = jnp.expand_dims(array, axis=-1)
    return array


def _broadcast_like(array: jax.Array, reference: jax.Array) -> jax.Array:
    array = _expand_trailing_dims(array, reference.ndim)
    return jnp.broadcast_to(array, reference.shape)


def _index_at_axis(ndim: int, target_dim: int, index: int) -> Tuple[slice | int, ...]:
    if target_dim < 0:
        target_dim = ndim + target_dim
    idx = [slice(None)] * ndim
    idx[target_dim] = index
    return tuple(idx)

# Ultimate JAX-optimized version (even moveaxis is omitted) 
# As padding in JAX is efficient and supports specifying the axis directly, 
# we can avoid moving axes around (compare to Torch version).
def get_stencils(
    tensor: jax.Array,
    target_dim: int,
    pad_left: int = 2,
    pad_right: int = 1,
    mode: str = "circular",
) -> Tuple[jax.Array, ...]:
    if target_dim < 0:
        target_dim = tensor.ndim + target_dim
        
    # Directly specify padding on the target_dim, with all other dimensions set to (0,0).
    pad_width = [(0, 0)] * tensor.ndim
    pad_width[target_dim] = (pad_left, pad_right)
    
    # Directly pad the original tensor—no need to moveaxis back and forth!
    padded = jnp.pad(tensor, pad_width, mode=_normalize_mode(mode))
    
    original_size = tensor.shape[target_dim]
    stencils = []
    for offset in range(pad_left + pad_right + 1):
        stencils.append(
            jax.lax.slice_in_dim(
                padded,
                start_index=offset,
                limit_index=offset + original_size,
                axis=target_dim,
            )
        )
    return tuple(stencils)


def first_order_flux(
    N: jax.Array,
    Cg: jax.Array,
    land_mask: jax.Array,
    target_dim: int = 1,
    mode: Optional[str] = None,
) -> Tuple[jax.Array, jax.Array]:
    """First-order upwind flux, matching waden_hpc.FirstOrderFlux.

    Parameters
    ----------
    mode : {"circular", "replicate"}, optional
        Stencil padding along ``target_dim`` for spectra, velocity and mask.
        None preserves the original axis-dependent padding defaults.
        This selects stencil neighbors; it does not refresh ghost cells.
    """
    if mode is None:
        mode = "circular" if target_dim in [1] else "replicate"
    N_im1, N_i = get_stencils(N, target_dim, pad_left=1, pad_right=0, mode=mode)
    Cg_i, Cg_ip1 = get_stencils(Cg, target_dim, pad_left=0, pad_right=1, mode=mode)

    land_mask = land_mask.astype(jnp.float32)
    lm_i, lm_ip1 = get_stencils(land_mask, target_dim, pad_left=0, pad_right=1, mode=mode)
    land2sea_mask = _broadcast_like((lm_i == 0) & (lm_ip1 == 1), Cg_i)

    Cg_eff = jnp.where(land2sea_mask, Cg_ip1, Cg_i)
    Cg_eff_im1 = get_stencils(Cg_eff, target_dim, pad_left=1, pad_right=0, mode=mode)[0]

    Cg_b = 0.5 * (Cg_eff_im1 + Cg_eff)
    N_upwind = jnp.where(Cg_b >= 0, N_im1, N_i)
    FLN_minus = Cg_b * N_upwind
    FLN_plus = get_stencils(FLN_minus, target_dim, pad_left=0, pad_right=1, mode=mode)[1]
    return FLN_minus, FLN_plus


def _quickest_tvd_limiter(
    N: jax.Array,
    Cg_b: jax.Array,
    Nb: jax.Array,
    CFL: jax.Array,
    target_dim: int,
    mode: str,
    eps: float,
    N_stencils: Optional[Tuple[jax.Array, jax.Array, jax.Array, jax.Array]] = None,
) -> jax.Array:
    if N_stencils is None:
        N_im2, N_im1, N_i, N_ip1 = get_stencils(N, target_dim, pad_left=2, pad_right=1, mode=mode)
    else:
        N_im2, N_im1, N_i, N_ip1 = N_stencils

    is_positive = Cg_b >= 0
    N_c = jnp.where(is_positive, N_im1, N_i)
    N_u = jnp.where(is_positive, N_im2, N_ip1)
    N_d = jnp.where(is_positive, N_i, N_im1)

    DQ = N_d - N_u
    DQNZ = jnp.sign(DQ) * jnp.clip(jnp.abs(DQ), min=eps)
    DQNZ = jnp.where(DQ == 0, -eps, DQNZ)

    Nc_tilde = jnp.clip((N_c - N_u) / DQNZ, -0.1, 1.1)
    Nb_tilde = jnp.maximum((Nb - N_u) / DQNZ, Nc_tilde)
    CFL = jnp.clip(jnp.abs(CFL), min=eps)

    Nclimit = Nc_tilde / CFL
    Nb_tilde = jnp.minimum(Nb_tilde, jnp.clip(Nclimit, max=1.0))

    Nclimit2 = ((N_c / CFL) - N_u) / DQNZ
    Nc_tilde = jnp.where(
        DQ < 0,
        jnp.maximum(Nc_tilde, Nclimit2),
        jnp.minimum(Nc_tilde, Nclimit2),
    )
    Nc_rev = N_u + Nc_tilde * DQ
    Nb_rev = N_u + Nb_tilde * DQ

    # Definition of CFAC see Page 129 of WW3 Manual v6.07, it helps to judge the monotonicity.
    # If |Nc_tilde - 0.5| < 0.5 means 0 < Nc_tilde <= 1, then use Nb_rev; else use Nc_rev.
    CFAC = jnp.clip(jnp.floor(2.0 * jnp.abs(Nc_tilde - 0.5)), 0.0, 1.0)

    N_c = jnp.where(CFL > 1.0, Nc_rev, N_c)
    return (1.0 - CFAC) * Nb_rev + CFAC * N_c


def _theta_tvd_limiter(
    N: jax.Array,
    Cg_b: jax.Array,
    Nb: jax.Array,
    CFL: jax.Array,
    target_dim: int,
    mode: str,
    eps: float,
    N_stencils: Optional[Tuple[jax.Array, jax.Array, jax.Array, jax.Array]] = None,
) -> jax.Array:
    if N_stencils is None:
        N_im2, N_im1, N_i, N_ip1 = get_stencils(N, target_dim, pad_left=2, pad_right=1, mode=mode)
    else:
        N_im2, N_im1, N_i, N_ip1 = N_stencils

    is_positive = Cg_b >= 0
    N_c = jnp.where(is_positive, N_im1, N_i)
    N_u = jnp.where(is_positive, N_im2, N_ip1)
    N_d = jnp.where(is_positive, N_i, N_im1)

    DQ = N_d - N_u
    DQNZ = jnp.sign(DQ) * jnp.clip(jnp.abs(DQ), min=eps)
    DQNZ = jnp.where(DQ == 0, -eps, DQNZ)

    Nc_tilde = (N_c - N_u) / DQNZ
    Nb_tilde = jnp.maximum((Nb - N_u) / DQNZ, jnp.clip(Nc_tilde, min=-0.1, max=1.1))
    CFL = jnp.clip(jnp.abs(CFL), min=eps)

    Nclimit = ((N_c / CFL) - N_u) / DQNZ
    Nb_tilde = jnp.minimum(Nb_tilde, jnp.clip(Nclimit, max=1.0))
    Nb_tilde = jnp.where(
        DQ < 0,
        jnp.maximum(Nb_tilde, Nclimit),
        jnp.minimum(Nb_tilde, Nclimit),
    )

    Nc_tilde = jnp.where(
        DQ < 0,
        jnp.maximum(Nc_tilde, Nclimit),
        jnp.minimum(Nc_tilde, Nclimit),
    )

    Nc_rev = N_u + Nc_tilde * DQ
    Nb_rev = N_u + Nb_tilde * DQ
    # Definition of CFAC see Page 129 of WW3 Manual v6.07, it helps to judge the monotonicity.
    # If |Nc_tilde - 0.5| < 0.5 means 0 < Nc_tilde <= 1, then use Nb_rev; else use Nc_rev.
    CFAC = jnp.clip(jnp.floor(2.0 * jnp.abs(Nc_tilde - 0.5)), 0.0, 1.0)
    return (1.0 - CFAC) * Nb_rev + CFAC * Nc_rev


def _handle_land_boundaries(
    N: jax.Array,
    Cg: jax.Array,
    Cg_b: jax.Array,
    Nb: jax.Array,
    land_mask: jax.Array,
    target_dim: int,
    mode: str,
    N_stencils: Optional[Tuple[jax.Array, jax.Array, jax.Array, jax.Array]] = None,
    Cg_stencils: Optional[Tuple[jax.Array, jax.Array]] = None,
) -> Tuple[jax.Array, jax.Array]:
    if N_stencils is None:
        N_im1, N_i = get_stencils(N, target_dim, pad_left=1, pad_right=0, mode=mode)
    else:
        _, N_im1, N_i, _ = N_stencils

    land_mask = land_mask.astype(jnp.float32)
    lm_im1, lm_i, lm_ip1 = get_stencils(land_mask, target_dim, pad_left=1, pad_right=1, mode=mode)
    neighbor_land_mask = _broadcast_like(((lm_i == 0) | (lm_im1 == 0) | (lm_ip1 == 0)), N)

    if Cg_stencils is None:
        Cg_i, Cg_ip1 = get_stencils(Cg, target_dim, pad_left=0, pad_right=1, mode=mode)
    else:
        Cg_i, Cg_ip1 = Cg_stencils

    # Reuse the already extracted stencils so the land fallback does not rerun
    # a second padding/slicing pass through the full field.
    land2sea_mask = _broadcast_like((lm_i == 0) & (lm_ip1 == 1), Cg_i)
    Cg_eff = jnp.where(land2sea_mask, Cg_ip1, Cg_i)
    Cg_eff_im1 = get_stencils(Cg_eff, target_dim, pad_left=1, pad_right=0, mode=mode)[0]
    Cg_b_1order = 0.5 * (Cg_eff_im1 + Cg_eff)
    N_upwind = jnp.where(Cg_b_1order >= 0, N_im1, N_i)
    FLN_minus_1order = Cg_b_1order * N_upwind

    FLN_minus = jnp.where(neighbor_land_mask, FLN_minus_1order, Cg_b * Nb)
    FLN_plus = get_stencils(FLN_minus, target_dim, pad_left=0, pad_right=1, mode=mode)[1]

    sea2land_mask = _broadcast_like((lm_i == 1) & (lm_ip1 == 0), N) & (Cg >= 0)
    FLN_plus = jnp.where(sea2land_mask, Cg * N, FLN_plus)
    return FLN_minus, FLN_plus


@gin.configurable
def quickest_flux(
    N: jax.Array,
    Cg: jax.Array,
    Dgrid: jax.Array,
    target_dim: int = 1,
    land_mask: Optional[jax.Array] = None,
    dt: float = 1.0,
    eps: float = 1e-9,
    mode: Optional[str] = None,
) -> Tuple[jax.Array, jax.Array]:
    """QUICKEST flux with the same TVD limiter logic as waden_hpc.

    Parameters
    ----------
    mode : {"circular", "replicate"}, optional
        Stencil padding along ``target_dim`` for spectra, velocity and mask.
        None preserves the original axis-dependent padding defaults.
        This selects stencil neighbors; it does not refresh ghost cells.
    """
    if mode is None:
        mode = "circular" if target_dim in [1, 3] else "replicate"

    N_im2, N_im1, N_i, N_ip1 = get_stencils(N, target_dim, pad_left=2, pad_right=1, mode=mode)
    Cg_im1, Cg_i, Cg_ip1 = get_stencils(Cg, target_dim, pad_left=1, pad_right=1, mode=mode)
    N_stencils = (N_im2, N_im1, N_i, N_ip1)

    Dgrid_expanded = _broadcast_like(Dgrid, N_i)
    safe_Dgrid = jnp.clip(Dgrid_expanded, min=eps)
    Cg_b = 0.5 * (Cg_im1 + Cg_i)
    CFL = (Cg_b * dt) / safe_Dgrid

    is_positive = Cg_b >= 0
    CU_positive = (N_im2 - 2.0 * N_im1 + N_i) / (safe_Dgrid ** 2)
    CU_negative = (N_im1 - 2.0 * N_i + N_ip1) / (safe_Dgrid ** 2)
    CU = jnp.where(is_positive, CU_positive, CU_negative)

    Nb = 0.5 * ((1 + CFL) * N_im1 + (1 - CFL) * N_i)
    Nb = Nb - (1 - CFL ** 2) / 6.0 * CU * (Dgrid_expanded ** 2)
    Nb = _quickest_tvd_limiter(N, Cg_b, Nb, CFL, target_dim, mode, eps, N_stencils=N_stencils)

    if land_mask is not None:
        return _handle_land_boundaries(
            N,
            Cg,
            Cg_b,
            Nb,
            land_mask,
            target_dim,
            mode,
            N_stencils=N_stencils,
            Cg_stencils=(Cg_i, Cg_ip1),
        )

    FLN_minus = Cg_b * Nb
    FLN_plus = get_stencils(FLN_minus, target_dim, pad_left=0, pad_right=1, mode=mode)[1]
    return FLN_minus, FLN_plus


@gin.configurable
def theta_flux(
    N: jax.Array,
    Cg: jax.Array,
    Dgrid: jax.Array,
    target_dim: int = 3,
    land_mask: Optional[jax.Array] = None,
    dt: float = 1.0,
    eps: float = 1e-9,
) -> Tuple[jax.Array, jax.Array]:
    """Theta-dimension flux with the specialized limiter from waden_hpc."""
    mode = "circular" if target_dim in [1, 3] else "replicate"

    N_im2, N_im1, N_i, N_ip1 = get_stencils(N, target_dim, pad_left=2, pad_right=1, mode=mode)
    Cg_im1, Cg_i, Cg_ip1 = get_stencils(Cg, target_dim, pad_left=1, pad_right=1, mode=mode)
    N_stencils = (N_im2, N_im1, N_i, N_ip1)

    Dgrid_expanded = _broadcast_like(Dgrid, N_i)
    safe_Dgrid = jnp.clip(Dgrid_expanded, min=eps)
    Cg_b = 0.5 * (Cg_im1 + Cg_i)
    CFL = (jnp.abs(Cg_b) * dt) / safe_Dgrid

    is_positive = Cg_b >= 0
    CU_positive = (N_im2 - 2.0 * N_im1 + N_i) / (safe_Dgrid ** 2)
    CU_negative = (N_im1 - 2.0 * N_i + N_ip1) / (safe_Dgrid ** 2)
    CU = jnp.where(is_positive, CU_positive, CU_negative)

    Nb = 0.5 * ((1 + CFL) * N_im1 + (1 - CFL) * N_i)
    Nb = Nb - (1 - CFL ** 2) / 6.0 * CU * (Dgrid_expanded ** 2)
    Nb = _theta_tvd_limiter(N, Cg_b, Nb, CFL, target_dim, mode, eps, N_stencils=N_stencils)

    if land_mask is not None:
        return _handle_land_boundaries(
            N,
            Cg,
            Cg_b,
            Nb,
            land_mask,
            target_dim,
            mode,
            N_stencils=N_stencils,
            Cg_stencils=(Cg_i, Cg_ip1),
        )

    FLN_minus = Cg_b * Nb
    FLN_plus = get_stencils(FLN_minus, target_dim, pad_left=0, pad_right=1, mode=mode)[1]
    return FLN_minus, FLN_plus


def _calculate_wavenumber_grid(
    wavenum: jax.Array,
    target_dim: int,
    eps: float,
) -> jax.Array:
    mode = "replicate"
    k_im1, k_i, k_ip1 = get_stencils(wavenum, target_dim, pad_left=1, pad_right=1, mode=mode)
    DX2 = k_ip1 - k_i
    return jnp.where(DX2 == 0, eps, DX2)


def _apply_wavenumber_boundaries(
    FLN_minus: jax.Array,
    N: jax.Array,
    Cg: jax.Array,
    wavenum: jax.Array,
    target_dim: int,
    khf: Optional[float],
    m: float,
    khf_index: Optional[int],
) -> Tuple[jax.Array, jax.Array]:
    mode = "replicate"
    FLN_minus = FLN_minus.at[_index_at_axis(FLN_minus.ndim, target_dim, 0)].set(0.0)

    if khf is not None and khf_index is not None:
        Cg_im1, Cg_i = get_stencils(Cg, target_dim, pad_left=1, pad_right=0, mode=mode)
        Cg_b = 0.5 * (Cg_im1 + Cg_i)

        N_hf = jnp.take(N, khf_index, axis=target_dim)
        Cg_last = jnp.take(Cg, Cg.shape[target_dim] - 1, axis=target_dim)
        Cg_b_last = jnp.take(Cg_b, Cg_b.shape[target_dim] - 1, axis=target_dim)
        ratio = jnp.clip(Cg_last / khf, min=1e-9)
        tail_flux = Cg_b_last * N_hf * (ratio ** (-(m + 2.0)))
        FLN_minus = FLN_minus.at[_index_at_axis(FLN_minus.ndim, target_dim, -1)].set(tail_flux)

    FLN_plus = get_stencils(FLN_minus, target_dim, pad_left=0, pad_right=1, mode=mode)[1]
    return FLN_minus, FLN_plus


@gin.configurable
def wavenumber_flux(
    N: jax.Array,
    Cg: jax.Array,
    wavenum: jax.Array,
    target_dim: int = 4,
    land_mask: Optional[jax.Array] = None,
    dt: float = 1.0,
    khf: Optional[float] = None,
    m: float = 5.0,
    khf_index: Optional[int] = None,
    eps: float = 1e-9,
) -> Tuple[jax.Array, jax.Array]:
    """Wavenumber-dimension flux using non-periodic k-grid boundaries."""
    del land_mask
    Dgrid = _calculate_wavenumber_grid(wavenum, target_dim, eps)
    FLN_minus, _ = theta_flux(
        N=N,
        Cg=Cg,
        Dgrid=Dgrid,
        target_dim=target_dim,
        land_mask=None,
        dt=dt,
        eps=eps,
    )
    return _apply_wavenumber_boundaries(FLN_minus, N, Cg, wavenum, target_dim, khf, m, khf_index)


@gin.configurable
def calculate_flux(
    N: jax.Array,
    Cg: jax.Array,
    scheme: str = "first_order",
    target_dim: int = 1,
    **kwargs,
) -> Tuple[jax.Array, jax.Array]:
    """Factory function for all flux variants."""
    scheme = scheme.lower()
    if scheme == "first_order":
        return first_order_flux(N=N, Cg=Cg, target_dim=target_dim, **kwargs)
    if scheme == "quickest":
        return quickest_flux(N=N, Cg=Cg, target_dim=target_dim, **kwargs)
    if scheme == "theta":
        return theta_flux(N=N, Cg=Cg, target_dim=target_dim, **kwargs)
    if scheme == "wavenumber":
        return wavenumber_flux(N=N, Cg=Cg, target_dim=target_dim, **kwargs)
    raise ValueError(f"Unknown flux scheme: {scheme}")


@gin.register
def pr1flux(
    N: jax.Array,
    Cg: jax.Array,
    land_mask: jax.Array,
    target_dim: int = 1,
    mode: Optional[str] = None,
) -> Tuple[jax.Array, jax.Array]:
    return first_order_flux(
        N=N, Cg=Cg, land_mask=land_mask, target_dim=target_dim,
        **({"mode": mode} if mode is not None else {}),
    )


@gin.register
def qckflux(
    N: jax.Array,
    Cg: jax.Array,
    land_mask: jax.Array,
    Dgrid: jax.Array,
    dt: float = 1.0,
    target_dim: int = 1,
    mode: Optional[str] = None,
) -> Tuple[jax.Array, jax.Array]:
    return quickest_flux(
        N=N, Cg=Cg, Dgrid=Dgrid, land_mask=land_mask, dt=dt, target_dim=target_dim,
        **({"mode": mode} if mode is not None else {}),
    )


@gin.register
def qckflux4k(
    spectra: jax.Array,
    Cg: jax.Array,
    wavenum: jax.Array,
    mask: Optional[jax.Array] = None,
    dt: float = 1.0,
    khf: Optional[float] = None,
    m: float = 5.0,
    target_dim: int = 4,
    khf_index: Optional[int] = None,
) -> Tuple[jax.Array, jax.Array]:
    return wavenumber_flux(
        N=spectra,
        Cg=Cg,
        wavenum=wavenum,
        land_mask=mask,
        dt=dt,
        khf=khf,
        m=m,
        target_dim=target_dim,
        khf_index=khf_index,
    )