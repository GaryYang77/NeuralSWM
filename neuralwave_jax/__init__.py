# -*- coding: utf-8 -*-
"""NeuralWave JAX - JAX/Flax NNX implementation of NeuralWave model."""

from .embeddings import (
	FEATURE_GENERATOR_FACTORIES,
	FEATURE_GENERATOR_FUNCTIONS,
	FEATURE_GENERATOR_NAMES,
	create_feature_generator,
)
from .architecture import (
	ModelArchitecture,
	build_standard_jax_model,
	convert_torch_model_to_jax,
	create_jax_model_from_gin,
	load_converted_weights,
)
from .decoders import BaseDecoder, convert_torch_decoder_to_jax
from .encoders import BaseEncoder, convert_torch_encoder_to_jax
from .mappers import BaseSpatialMapper, BaseSpecMapper
from .parameterizations import (
	BaseParameterization,
	MLPParameterization,
	SamplingMLPParameterization,
	SamplingUNetParameterization,
	UNetParameterization,
	convert_torch_parameterization_to_jax,
)
from .transforms import BaseDeTransform, BaseEnTransform, NoDeTransform, NoEnTransform

__all__ = [
	"FEATURE_GENERATOR_FACTORIES",
	"FEATURE_GENERATOR_FUNCTIONS",
	"FEATURE_GENERATOR_NAMES",
	"ModelArchitecture",
	"BaseDecoder",
	"BaseDeTransform",
	"BaseEncoder",
	"BaseEnTransform",
	"BaseParameterization",
	"BaseSpatialMapper",
	"BaseSpecMapper",
	"MLPParameterization",
	"NoDeTransform",
	"NoEnTransform",
	"SamplingMLPParameterization",
	"SamplingUNetParameterization",
	"UNetParameterization",
	"build_standard_jax_model",
	"convert_torch_model_to_jax",
	"convert_torch_decoder_to_jax",
	"convert_torch_encoder_to_jax",
	"convert_torch_parameterization_to_jax",
	"create_jax_model_from_gin",
	"create_feature_generator",
	"load_converted_weights",
]
