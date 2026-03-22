# -*- coding: utf-8 -*-
"""Training infrastructure for NeuralWave JAX."""

from .jax_bridge import iter_staged_batches, stage_batch, stage_value
from .jax_training import (
	create_optimizer,
	current_learning_rate,
	eval_epoch,
	eval_step,
	extract_host_param_values,
	extract_host_training_state,
	restore_checkpoint,
	save_checkpoint,
	set_global_seed,
	train_epoch,
	train_model,
	train_step,
)

__all__ = [
	"create_optimizer",
	"current_learning_rate",
	"eval_epoch",
	"eval_step",
	"extract_host_param_values",
	"extract_host_training_state",
	"iter_staged_batches",
	"restore_checkpoint",
	"save_checkpoint",
	"set_global_seed",
	"stage_batch",
	"stage_value",
	"train_epoch",
	"train_model",
	"train_step",
]
