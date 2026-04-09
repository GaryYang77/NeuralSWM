# -*- coding: utf-8 -*-
"""NeuralWave JAX - JAX/Flax NNX implementation of NeuralWave model.

Import this package lazily so lightweight consumers like
``neuralwave_jax.typing`` do not eagerly import gin-configurable model
modules and pollute unrelated pytest sessions.
"""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
	"FEATURE_GENERATOR_FACTORIES": (".embeddings", "FEATURE_GENERATOR_FACTORIES"),
	"FEATURE_GENERATOR_FUNCTIONS": (".embeddings", "FEATURE_GENERATOR_FUNCTIONS"),
	"FEATURE_GENERATOR_NAMES": (".embeddings", "FEATURE_GENERATOR_NAMES"),
	"create_feature_generator": (".embeddings", "create_feature_generator"),
	"ModelArchitecture": (".architecture", "ModelArchitecture"),
	"build_standard_jax_model": (".architecture", "build_standard_jax_model"),
	"convert_torch_model_to_jax": (".architecture", "convert_torch_model_to_jax"),
	"create_jax_model_from_gin": (".architecture", "create_jax_model_from_gin"),
	"load_converted_weights": (".architecture", "load_converted_weights"),
	"BaseDecoder": (".decoders", "BaseDecoder"),
	"convert_torch_decoder_to_jax": (".decoders", "convert_torch_decoder_to_jax"),
	"BaseEncoder": (".encoders", "BaseEncoder"),
	"convert_torch_encoder_to_jax": (".encoders", "convert_torch_encoder_to_jax"),
	"BaseSpatialMapper": (".mappers", "BaseSpatialMapper"),
	"BaseSpecMapper": (".mappers", "BaseSpecMapper"),
	"BaseParameterization": (".parameterizations", "BaseParameterization"),
	"MLPParameterization": (".parameterizations", "MLPParameterization"),
	"SamplingMLPParameterization": (".parameterizations", "SamplingMLPParameterization"),
	"SamplingUNetParameterization": (".parameterizations", "SamplingUNetParameterization"),
	"UNetParameterization": (".parameterizations", "UNetParameterization"),
	"convert_torch_parameterization_to_jax": (".parameterizations", "convert_torch_parameterization_to_jax"),
	"BaseDeTransform": (".transforms", "BaseDeTransform"),
	"BaseEnTransform": (".transforms", "BaseEnTransform"),
	"NoDeTransform": (".transforms", "NoDeTransform"),
	"NoEnTransform": (".transforms", "NoEnTransform"),
}

_SUBMODULES = {
	"architecture": ".architecture",
	"decoders": ".decoders",
	"embeddings": ".embeddings",
	"encoders": ".encoders",
	"mappers": ".mappers",
	"parameterizations": ".parameterizations",
	"transforms": ".transforms",
	"typing": ".typing",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
	module_name = _SUBMODULES.get(name)
	if module_name is not None:
		module = import_module(module_name, __name__)
		globals()[name] = module
		return module

	target = _EXPORTS.get(name)
	if target is None:
		raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

	module = import_module(target[0], __name__)
	value = getattr(module, target[1])
	globals()[name] = value
	return value


def __dir__() -> list[str]:
	return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
