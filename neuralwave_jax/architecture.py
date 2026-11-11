# -*- coding: utf-8 -*-
"""End-to-end physics and neural model assembly for NeuralSWM."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import gin
import jax
import jax.numpy as jnp
from flax import nnx

from networks_jax.conversion import _load_layernorm, _load_linear, convert_torch_to_jax
from networks_jax.mlp import MLP
from networks_jax.unet import UNet
from neuralwave_jax.decoders import BaseDecoder
from neuralwave_jax.embeddings import create_feature_generator
from neuralwave_jax.encoders import BaseEncoder, _as_array
from neuralwave_jax.mappers import BaseSpatialMapper, BaseSpecMapper
from neuralwave_jax.parameterizations import (
    BaseParameterization,
    MLPParameterization,
    SamplingMLPParameterization,
    SamplingUNetParameterization,
    UNetParameterization,
    convert_torch_parameterization_to_jax,
)
from neuralwave_jax.transforms import BaseDeTransform, BaseEnTransform
from neuralwave_jax.typing import BoundaryCondition, EnvironmentDataDict, FieldSpectra, Freqs, Lon, Lat, MetadataDict, Theta, ValidMask
from physics_jax.boundary import apply_boundary_condition, update_absorb_boundary
from physics_jax.gse_alleviation import GSESpatialAveraging
from physics_jax.integrator import CHECKPOINT_NONE, model_advance
from physics_jax.physics import compute_group_velocity, solve_wavenumber
from physics_jax.tendencies import (
    k_tendency,
    neural_k_tendency,
    neural_theta_tendency,
    sampling_neural_k_tendency,
    sampling_neural_theta_tendency,
    theta_tendency,
)


SPEC_SHAPE = (24, 30)
STANDARD_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DEFAULT_CONFIG_FILE = STANDARD_CONFIG_DIR / "model_mlpParam_c5_sdnEmb2_NNTend.gin"

_BASE_METADATA = {
    "gravity": 9.806,
    "coordinate_type": "Spherical",
    "r_earth": 6366197.7236758135,
    "dt_global": 3600,
    "dt_x": 3600,
    "dt_y": 3600,
    "dt_th": 0,
    "dt_k": 0,
    "dt_stot": 0,
    "dt_gse": 0,
    "yfirst": True,
    "FACHFA": 1.0,
    "FACVX": 1.0,
    "FACVY": 1.0,
    "FACTH": 1.0,
    "FACK": 1.0,
    "FDG": 1.0,
    "FULCR": False,
    "khf": 10.0,
    "m": 5.0,
}

_STANDARD_MODEL_CONFIGS = {
    "default_config": {
        "metadata": {},
        "parameterization": "base",
    },
    "model_unetParam_c5": {
        "metadata": {"dt_stot": 3600, "FACTH": 0.0, "FACK": 0.0, "FDG": 0.0},
        "parameterization": "unet",
    },
    "model_unetParam_c5_sampling": {
        "metadata": {"dt_stot": 3600, "FACTH": 0.0, "FACK": 0.0, "FDG": 0.0},
        "parameterization": "sampling_unet",
    },
    "model_mlpParam_c5_sdnEmb2_NNTend": {
        "metadata": {"dt_th": 3600, "dt_k": 3600, "dt_stot": 3600},
        "parameterization": "mlp",
        "theta_network": True,
        "k_network": True,
    },
    "model_mlpParam_c5_sdnEmb2_NNTend_gse": {
        "metadata": {"dt_th": 3600, "dt_k": 3600, "dt_stot": 3600, "dt_gse": 1800},
        "parameterization": "mlp",
        "theta_network": True,
        "k_network": True,
        "gse": {
            "enabled": True,
            "alpha_s": 1.0,
            "alpha_n": 1.0,
            "periodic_x": True,
            "periodic_y": False,
            "renormalize_land_blocked": True,
            "preserve_spectral_totals": True,
            "eps": 1e-8,
            "max_corner_extent": 1.0,
        },
    },
    "model_mlpParam_c5_sdnEmb2_NNTend_sampling": {
        "metadata": {"dt_th": 3600, "dt_k": 3600, "dt_stot": 3600},
        "parameterization": "sampling_mlp",
        "parameterization_sample_ratio": 0.5,
        "parameterization_min_samples": 1,
        "parameterization_num_intra_batch_block": 20,
        "theta_network": True,
        "k_network": True,
        "theta_transport_sample_ratio": 0.5,
        "theta_transport_min_samples": 1,
        "theta_transport_num_intra_batch_block": 20,
        "k_transport_sample_ratio": 0.5,
        "k_transport_min_samples": 1,
        "k_transport_num_intra_batch_block": 20,
    },
}


def _metadata_for_config(config_name: str) -> dict[str, Any]:
    if config_name not in _STANDARD_MODEL_CONFIGS:
        raise KeyError(f"Unsupported standard config: {config_name}")
    metadata = deepcopy(_BASE_METADATA)
    metadata.update(_STANDARD_MODEL_CONFIGS[config_name].get("metadata", {}))
    return {"metadata": metadata}


def _default_rngs(rng_seed: int) -> nnx.Rngs:
    return nnx.Rngs(rng_seed)


def _common_encoder() -> BaseEncoder:
    return BaseEncoder(
        spectra_entransform=BaseEnTransform(),
        spectra_detransform=BaseDeTransform(),
        spectra_mapper=BaseSpecMapper(),
        spatial_mapper=BaseSpatialMapper(),
    )


def _common_decoder() -> BaseDecoder:
    return BaseDecoder(
        spectra_entransform=BaseEnTransform(),
        spectra_detransform=BaseDeTransform(),
        spectra_mapper=BaseSpecMapper(),
        spatial_mapper=BaseSpatialMapper(),
    )


def _common_feature_generators() -> dict[str, Any]:
    return {
        "wind": create_feature_generator("WindEmbeddings", spec_shape=SPEC_SHAPE),
        "sdn": create_feature_generator("SdnEmbeddings2", spec_shape=SPEC_SHAPE),
        "wwInter": create_feature_generator("WwInterEmbeddings", spec_shape=SPEC_SHAPE),
    }


def _build_parameterization(config_name: str, rng_seed: int):
    rngs = _default_rngs(rng_seed)
    spec = _STANDARD_MODEL_CONFIGS[config_name]
    parameterization_kind = spec["parameterization"]

    if parameterization_kind == "base":
        return BaseParameterization()

    common_kwargs = {
        "spectra_entransform": BaseEnTransform(),
        "spectra_detransform": BaseDeTransform(),
        "spectra_mapper": BaseSpecMapper(),
        "spatial_mapper": BaseSpatialMapper(),
        "feature_generators": _common_feature_generators(),
        "spec_shape": SPEC_SHAPE,
    }

    if parameterization_kind == "unet":
        return UNetParameterization(
            **common_kwargs,
            unet=UNet(in_channels=4, out_channels=1, base_channels=32, depth=4, rngs=rngs),
        )

    if parameterization_kind == "sampling_unet":
        return SamplingUNetParameterization(
            **common_kwargs,
            unet=UNet(in_channels=4, out_channels=1, base_channels=32, depth=4, rngs=rngs),
            sample_ratio=1,
            min_samples=1,
            num_intra_batch_block=25,
        )

    if parameterization_kind == "mlp":
        return MLPParameterization(
            **common_kwargs,
            mlp_input_dim=2880,
            rngs=rngs,
        )

    if parameterization_kind == "sampling_mlp":
        return SamplingMLPParameterization(
            **common_kwargs,
            mlp_input_dim=2880,
            sample_ratio=spec.get("parameterization_sample_ratio", 0.2),
            min_samples=spec.get("parameterization_min_samples", 1),
            num_intra_batch_block=spec.get("parameterization_num_intra_batch_block"),
            rngs=rngs,
        )

    raise ValueError(f"Unsupported parameterization kind: {parameterization_kind}")


def _build_transport_network(enabled: bool, rng_seed: int) -> MLP | None:
    if not enabled:
        return None
    return MLP(
        in_channels=90,
        out_channels=60,
        depth=2,
        hidden_dim=128,
        use_layernorm=True,
        rngs=_default_rngs(rng_seed),
    )


def _torch_round5(value: jax.Array) -> jax.Array:
    return jnp.round(value * 1e5) * 1e-5


def _resolve_target_device(*values: Any):
    for value in values:
        if isinstance(value, jax.Array):
            return next(iter(value.devices()))

    backend = jax.default_backend()
    if backend == "gpu":
        return jax.devices("gpu")[0]
    if backend == "tpu":
        return jax.devices("tpu")[0]
    return jax.devices("cpu")[0]


def _device_put_metadata_arrays(metadata: dict[str, Any], device) -> dict[str, Any]:
    for key, value in metadata.items():
        if isinstance(value, jax.Array):
            metadata[key] = jax.device_put(value, device)
    return metadata


def _safe_state_dict_value(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def _normalize_environment_data(environments: Mapping[str, Any], *, require_bathymetry: bool) -> EnvironmentDataDict:
    normalized = {key: _as_array(value) for key, value in environments.items()}
    if require_bathymetry and "bathymetry" not in normalized:
        normalized["bathymetry"] = normalized["depth"][..., None, None]
    return normalized


def _extract_prefixed_state_dict(state_dict: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    prefix_with_dot = f"{prefix}."
    return {
        key[len(prefix_with_dot) :]: value
        for key, value in state_dict.items()
        if key.startswith(prefix_with_dot)
    }


def _load_transport_network_from_state_dict(state_dict: Mapping[str, Any], jax_module: MLP) -> None:
    mapped = {
        "mlp.0.weight": state_dict["0.weight"],
        "mlp.0.bias": state_dict["0.bias"],
        "mlp.1.weight": state_dict["1.weight"],
        "mlp.1.bias": state_dict["1.bias"],
        "mlp.2.weight": state_dict["3.weight"],
        "mlp.2.bias": state_dict["3.bias"],
        "mlp.3.weight": state_dict["4.weight"],
        "mlp.3.bias": state_dict["4.bias"],
        "mlp.4.weight": state_dict["6.weight"],
        "mlp.4.bias": state_dict["6.bias"],
    }
    convert_torch_to_jax(mapped, jax_module)


def _load_parameterization_from_state_dict(state_dict: Mapping[str, Any], parameterization) -> None:
    if isinstance(parameterization, (MLPParameterization, SamplingMLPParameterization)):
        _load_linear("mlp.0", state_dict, parameterization.mlp.linear0)
        _load_layernorm("mlp.1", state_dict, parameterization.mlp.norm0)
        _load_linear("mlp.3", state_dict, parameterization.mlp.linear1)
        _load_layernorm("mlp.4", state_dict, parameterization.mlp.norm1)
        _load_linear("mlp.6", state_dict, parameterization.mlp.linear2)
        _load_layernorm("mlp.7", state_dict, parameterization.mlp.norm2)
        _load_linear("mlp.9", state_dict, parameterization.mlp.linear3)
        return

    if isinstance(parameterization, (UNetParameterization, SamplingUNetParameterization)):
        convert_torch_to_jax(_extract_prefixed_state_dict(state_dict, "unet"), parameterization.unet)
        return


@gin.configurable("JaxNeuralWave")
class ModelArchitecture(nnx.Module):
    def __init__(
        self,
        config: Any = gin.REQUIRED,
        encoder: BaseEncoder = gin.REQUIRED,
        parameterization: BaseParameterization = gin.REQUIRED,
        integrator=model_advance,
        decoder: BaseDecoder = gin.REQUIRED,
        wavenum_solver=solve_wavenumber,
        group_velocity_calculator=compute_group_velocity,
        boundary_processor=update_absorb_boundary,
        apply_boundary_func=apply_boundary_condition,
        theta_transport_network: MLP | None = None,
        k_transport_network: MLP | None = None,
        theta_transport_sample_ratio: float | None = None,
        theta_transport_min_samples: int = 1,
        theta_transport_num_intra_batch_block: int | None = None,
        theta_transport_default_rng_seed: int = 0,
        k_transport_sample_ratio: float | None = None,
        k_transport_min_samples: int = 1,
        k_transport_num_intra_batch_block: int | None = None,
        k_transport_default_rng_seed: int = 1,
        gse_alleviation: GSESpatialAveraging | None = None,
        checkpoint_level: str = CHECKPOINT_NONE,
    ):
        self.config = config
        self.metadata = deepcopy(config.get("metadata", {}))
        self.encoder = encoder
        self.parameterization = parameterization
        self.integrator = integrator
        self.decoder = decoder
        self.wavenum_solver = wavenum_solver
        self.group_velocity_calculator = group_velocity_calculator
        self.boundary_processor = boundary_processor
        self.apply_boundary_func = apply_boundary_func
        self.theta_transport_network = theta_transport_network
        self.k_transport_network = k_transport_network
        self.theta_transport_sample_ratio = theta_transport_sample_ratio
        self.theta_transport_min_samples = theta_transport_min_samples
        self.theta_transport_num_intra_batch_block = theta_transport_num_intra_batch_block
        self.theta_transport_default_rng_seed = theta_transport_default_rng_seed
        self.k_transport_sample_ratio = k_transport_sample_ratio
        self.k_transport_min_samples = k_transport_min_samples
        self.k_transport_num_intra_batch_block = k_transport_num_intra_batch_block
        self.k_transport_default_rng_seed = k_transport_default_rng_seed
        self.gse_alleviation = gse_alleviation
        self.checkpoint_level = checkpoint_level

    def set_wave_environment(self, lon: Lon, lat: Lat, theta: Theta, freq: Freqs) -> ModelArchitecture:
        metadata = deepcopy(self.config.get("metadata", {}))
        target_device = _resolve_target_device(lon, lat, theta, freq)

        lon = jax.device_put(_as_array(lon).astype(jnp.float32), target_device)
        lat = jax.device_put(_as_array(lat).astype(jnp.float32), target_device)
        theta = jax.device_put(_as_array(theta).astype(jnp.float32), target_device)
        freq = jax.device_put(_as_array(freq).astype(jnp.float32), target_device)

        lon_grid = lon.reshape(1, -1, 1, 1, 1)
        lat_grid = lat.reshape(1, 1, -1, 1, 1)
        theta_grid = theta.reshape(1, 1, 1, -1, 1)
        freq_grid = freq.reshape(1, 1, 1, 1, -1)

        if metadata["coordinate_type"] == "Spherical":
            lon_grid = lon_grid / 180.0 * jnp.pi
            lat_grid = lat_grid / 180.0 * jnp.pi

        metadata["lon"] = lon_grid
        metadata["lat"] = lat_grid
        metadata["theta"] = theta_grid
        metadata["freq"] = freq_grid
        metadata["Ntheta"] = int(theta.shape[0])
        metadata["Nk"] = int(freq.shape[0])
        metadata["DTH"] = jnp.asarray(2 * jnp.pi / metadata["Ntheta"], dtype=jnp.float32)

        freqc = jnp.pad(freq, (0, 1), constant_values=0.0)
        freqc = freqc.at[-1].set(1.0)
        metadata["DFreq"] = jnp.diff(freqc)

        lonc = jnp.concatenate((lon_grid[:, -2:-1], lon_grid, lon_grid[:, 0:1]), axis=1)
        latc = jnp.concatenate((lat_grid[:, :, -2:-1], lat_grid, lat_grid[:, :, 0:1]), axis=2)
        metadata["Dlon"] = jnp.abs(0.5 * (jnp.diff(lonc[:, 1:], axis=1) + jnp.diff(lonc[:, :-1], axis=1)))
        metadata["Dlat"] = jnp.abs(0.5 * (jnp.diff(latc[:, :, 1:], axis=2) + jnp.diff(latc[:, :, :-1], axis=2)))
        metadata["Dlon"] = metadata["Dlon"].at[:, 0].set(metadata["Dlon"][:, 1])
        metadata["Dlon"] = metadata["Dlon"].at[:, -1].set(metadata["Dlon"][:, -2])
        metadata["Dlat"] = metadata["Dlat"].at[:, :, 0].set(metadata["Dlat"][:, :, 1])
        metadata["Dlat"] = metadata["Dlat"].at[:, :, -1].set(metadata["Dlat"][:, :, -2])

        metadata["sinTheta"] = _torch_round5(jnp.sin(theta_grid))
        metadata["cosTheta"] = _torch_round5(jnp.cos(theta_grid))
        metadata["cosLAT"] = _torch_round5(jnp.cos(lat_grid))
        self.metadata = _device_put_metadata_arrays(metadata, target_device)
        return self

    def _resolve_integrator_kwargs(self) -> dict[str, Any]:
        integrator_kwargs = {}
        if self.theta_transport_network is not None:
            if self.theta_transport_sample_ratio is not None and self.theta_transport_sample_ratio > 0:
                integrator_kwargs["th_tendency_fn"] = partial(
                    sampling_neural_theta_tendency,
                    network_fn=self.theta_transport_network,
                    sample_ratio=self.theta_transport_sample_ratio,
                    min_samples=self.theta_transport_min_samples,
                    num_intra_batch_block=self.theta_transport_num_intra_batch_block,
                    default_rng_seed=self.theta_transport_default_rng_seed,
                )
            else:
                integrator_kwargs["th_tendency_fn"] = partial(
                    neural_theta_tendency,
                    network_fn=self.theta_transport_network,
                )
        else:
            integrator_kwargs["th_tendency_fn"] = theta_tendency

        if self.k_transport_network is not None:
            if self.k_transport_sample_ratio is not None and self.k_transport_sample_ratio > 0:
                integrator_kwargs["k_tendency_fn"] = partial(
                    sampling_neural_k_tendency,
                    network_fn=self.k_transport_network,
                    sample_ratio=self.k_transport_sample_ratio,
                    min_samples=self.k_transport_min_samples,
                    num_intra_batch_block=self.k_transport_num_intra_batch_block,
                    default_rng_seed=self.k_transport_default_rng_seed,
                )
            else:
                integrator_kwargs["k_tendency_fn"] = partial(
                    neural_k_tendency,
                    network_fn=self.k_transport_network,
                )
        else:
            integrator_kwargs["k_tendency_fn"] = k_tendency

        integrator_kwargs["checkpoint_level"] = self.checkpoint_level
        if self.gse_alleviation is not None:
            integrator_kwargs["gse_alleviation"] = self.gse_alleviation
        return integrator_kwargs

    def __call__(
        self,
        spectra: FieldSpectra,
        environments: EnvironmentDataDict,
        mask: ValidMask,
        boundary_condition: BoundaryCondition,
        **kwargs: Any,
    ) -> FieldSpectra:
        if self.metadata.get("freq") is None:
            raise ValueError("Wave environment metadata is not initialized. Call set_wave_environment first.")

        spectra = _as_array(spectra)
        mask = _as_array(mask)
        boundary_condition = _as_array(boundary_condition)
        environments = _normalize_environment_data(environments, require_bathymetry=True)

        freq = self.metadata["freq"]
        depth = environments["depth"][..., None, None]

        wavenum = self.wavenum_solver(freq=freq, depth=depth, metadata=self.metadata)
        group_velocity = self.group_velocity_calculator(freq=freq, wavenum=wavenum, depth=depth)

        physics_metadata: MetadataDict = {**self.metadata, "wavenum": wavenum, "Cg": group_velocity}

        enhanced_spectra = self.encoder(spectra=spectra, environdata=environments, mask=mask)
        stot = self.parameterization(
            spectra=enhanced_spectra,
            environdata=environments,
            metadata=physics_metadata,
            mask=mask,
            **kwargs,
        )
        integrated_spectra = self.integrator(
            spectra=enhanced_spectra,
            stot=stot,
            depth=depth,
            metadata=physics_metadata,
            mask=mask,
            boundary_condition=boundary_condition,
            **self._resolve_integrator_kwargs(),
        )
        output = self.decoder(spectra=integrated_spectra, environdata=environments, mask=mask)
        return self.apply_boundary_func(output, boundary_condition, mask)

    def get_physics_info(self, environments: EnvironmentDataDict) -> MetadataDict:
        environments = _normalize_environment_data(environments, require_bathymetry=False)
        depth = environments["depth"][..., None, None]
        freq = self.metadata["freq"]
        wavenum = self.wavenum_solver(freq=freq, depth=depth, metadata=self.metadata)
        group_velocity = self.group_velocity_calculator(freq=freq, wavenum=wavenum, depth=depth)
        return {
            "wavenum": wavenum,
            "group_velocity": group_velocity,
            "freq": freq,
            "depth": depth,
        }


# Below are helper functions for building and creating JAX models
def build_standard_jax_model(
    config_name: str,
    rng_seed: int = 0,
    checkpoint_level: str = CHECKPOINT_NONE,
) -> ModelArchitecture:
    standard_cfg = _STANDARD_MODEL_CONFIGS.get(config_name)
    if standard_cfg is None:
        raise KeyError(f"Unsupported standard config: {config_name}")

    gin.clear_config()

    return ModelArchitecture(
        config=_metadata_for_config(config_name),
        encoder=_common_encoder(),
        parameterization=_build_parameterization(config_name, rng_seed=rng_seed),
        integrator=model_advance,
        decoder=_common_decoder(),
        wavenum_solver=solve_wavenumber,
        group_velocity_calculator=compute_group_velocity,
        boundary_processor=update_absorb_boundary,
        apply_boundary_func=apply_boundary_condition,
        theta_transport_network=_build_transport_network(bool(standard_cfg.get("theta_network", False)), rng_seed + 1),
        k_transport_network=_build_transport_network(bool(standard_cfg.get("k_network", False)), rng_seed + 2),
        theta_transport_sample_ratio=standard_cfg.get("theta_transport_sample_ratio"),
        theta_transport_min_samples=standard_cfg.get("theta_transport_min_samples", 1),
        theta_transport_num_intra_batch_block=standard_cfg.get("theta_transport_num_intra_batch_block"),
        theta_transport_default_rng_seed=rng_seed + 3,
        k_transport_sample_ratio=standard_cfg.get("k_transport_sample_ratio"),
        k_transport_min_samples=standard_cfg.get("k_transport_min_samples", 1),
        k_transport_num_intra_batch_block=standard_cfg.get("k_transport_num_intra_batch_block"),
        k_transport_default_rng_seed=rng_seed + 4,
        gse_alleviation=(
            GSESpatialAveraging(**standard_cfg["gse"])
            if "gse" in standard_cfg
            else None
        ),
        checkpoint_level=checkpoint_level,
    )


def create_jax_model_from_gin(config_file: str | Path) -> ModelArchitecture:
    config_path = Path(config_file).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"JAX gin config not found: {config_path}")
    gin.clear_config()
    gin.parse_config_file(str(config_path))
    return ModelArchitecture()


def _extract_source_state_dict(torch_source: Any) -> Mapping[str, Any]:
    if hasattr(torch_source, "state_dict"):
        return torch_source.state_dict()

    if isinstance(torch_source, (str, Path)):
        import torch

        state = torch.load(torch_source, map_location="cpu")
        if isinstance(state, Mapping) and "model_state_dict" in state:
            return state["model_state_dict"]
        if isinstance(state, Mapping):
            return state
        raise TypeError(f"Unsupported checkpoint payload type: {type(state)}")

    if isinstance(torch_source, Mapping):
        if "model_state_dict" in torch_source and isinstance(torch_source["model_state_dict"], Mapping):
            return torch_source["model_state_dict"]
        return torch_source

    raise TypeError(f"Unsupported conversion source type: {type(torch_source)}")


def convert_torch_model_to_jax(torch_model, jax_model: ModelArchitecture) -> ModelArchitecture:
    if isinstance(
        jax_model.parameterization,
        (MLPParameterization, SamplingMLPParameterization, UNetParameterization, SamplingUNetParameterization),
    ):
        convert_torch_parameterization_to_jax(torch_model.parameterization, jax_model.parameterization)
    elif isinstance(jax_model.parameterization, BaseParameterization):
        pass
    else:
        raise NotImplementedError(f"Conversion for parameterization type {type(jax_model.parameterization)} is not implemented")

    if jax_model.theta_transport_network is not None and hasattr(torch_model.integrator.th_tendency, "network"):
        _load_transport_network_from_state_dict(torch_model.integrator.th_tendency.network.state_dict(), jax_model.theta_transport_network)

    if jax_model.k_transport_network is not None and hasattr(torch_model.integrator.k_tendency, "network"):
        _load_transport_network_from_state_dict(torch_model.integrator.k_tendency.network.state_dict(), jax_model.k_transport_network)

    return jax_model


def load_converted_weights(jax_model: ModelArchitecture, torch_source: Any) -> ModelArchitecture:
    if hasattr(torch_source, "parameterization") and hasattr(torch_source, "integrator"):
        return convert_torch_model_to_jax(torch_source, jax_model)

    state_dict = _extract_source_state_dict(torch_source)
    parameterization_state = _extract_prefixed_state_dict(state_dict, "parameterization")
    if parameterization_state and isinstance(
        jax_model.parameterization,
        (MLPParameterization, SamplingMLPParameterization, UNetParameterization, SamplingUNetParameterization),
    ):
        _load_parameterization_from_state_dict(parameterization_state, jax_model.parameterization)

    theta_state = _extract_prefixed_state_dict(state_dict, "integrator.th_tendency.network")
    if theta_state and jax_model.theta_transport_network is not None:
        _load_transport_network_from_state_dict(theta_state, jax_model.theta_transport_network)

    k_state = _extract_prefixed_state_dict(state_dict, "integrator.k_tendency.network")
    if k_state and jax_model.k_transport_network is not None:
        _load_transport_network_from_state_dict(k_state, jax_model.k_transport_network)

    return jax_model


__all__ = [
    "ModelArchitecture",
    "build_standard_jax_model",
    "convert_torch_model_to_jax",
    "create_jax_model_from_gin",
    "load_converted_weights",
]
