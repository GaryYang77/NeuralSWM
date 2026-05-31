# -*- coding: utf-8 -*-
"""Inference pipelines for NeuralWave JAX."""

from .jax_core import (
    StokesCache,
    align_to_model_device,
    compute_stokes_drift_vector_jax,
    compute_wave_parameters_pair_and_nan_jax,
    compute_wave_parameters_jax,
    create_inference_model,
    device_to_host,
    fast_stokes_drift,
    infer_single_step,
    infer_single_step_compiled,
    place_step_data,
    precompute_stokes_weights,
    rollout_batch,
    run_batch_inference,
)
from .jax_streaming import (
    AsyncPostProcessor,
    EvalMonitor,
    StepDataPrefetcher,
)

__all__ = [
    "AsyncPostProcessor",
    "EvalMonitor",
    "StepDataPrefetcher",
    "StokesCache",
    "align_to_model_device",
    "compute_stokes_drift_vector_jax",
    "compute_wave_parameters_pair_and_nan_jax",
    "compute_wave_parameters_jax",
    "create_inference_model",
    "device_to_host",
    "fast_stokes_drift",
    "infer_single_step",
    "infer_single_step_compiled",
    "place_step_data",
    "precompute_stokes_weights",
    "rollout_batch",
    "run_batch_inference",
]
