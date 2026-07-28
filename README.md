# NeuralSWM

**NeuralSWM** is a hybrid physics-AI framework for ocean wave modeling, implemented in [JAX](https://github.com/google/jax) / [Flax NNX](https://github.com/google/flax). It combines data-driven neural parameterizations with a differentiable surface wave dynamics solver, enabling end-to-end training and inference on spectral wave models.

NeuralSWM is the continuation of the [NeuralWave](https://github.com/GaryYang77/NeuralWave) project. The original NeuralWave codebase was implemented in PyTorch; this repository carries forward all core modeling logic and physics as the designated JAX implementation. All future development of the JAX version — including architecture improvements, new physics modules, and inference optimizations — takes place in this repository. The branch [``jax_version``](https://github.com/GaryYang77/NeuralWave/tree/jax_version) of NeuralWave is no longer maintained.

The framework covers the full modeling pipeline: raw ERA5 data ingestion, wave spectrum normalization, neural model training (single-device and distributed SPMD), source-term inference, and end-to-end streaming inference.

## Requirements

- Python 3.10+
- JAX 0.4.30+ (CPU or CUDA 12)
- See [requirements.txt](requirements.txt) for the full dependency list

> **Windows note**: JAX CUDA is not supported on Windows. Use CPU mode locally or deploy on Linux/WSL for GPU training.

## Installation

```bash
git clone https://github.com/GaryYang77/NeuralSWM.git
cd NeuralSWM
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start

Run the provided examples end-to-end with the demo dataset in `examples/data/`:

```bash
# 1. Train a JAX model from raw ERA5 source data
bash examples/demo_train_jax_from_source.sh

# 2. Run source-term inference with a trained checkpoint
bash examples/demo_infer_from_source_jax.sh

# 3. Run full end-to-end streaming inference
bash examples/demo_infer_e2e_jax.sh
```

Outputs are written to `examples/outputs/`.

### Regional and altimetry-assisted source training

Source mode can restrict training to a continuous lon/lat window and optionally
attach one altimetry NetCDF containing `swh(time, latitude, longitude)`:

```bash
python train_jax.py --data-mode source \
  --spectrum-dir /path/to/wave_spectrum_nc_2022 \
  --wave-nc /path/to/era5_wave_2022.nc \
  --wind-nc /path/to/era5_wind_2022.nc \
  --start-date "2022-01-01 00:00:00" \
  --end-date "2022-12-31 23:00:00" \
  --lon 110 125 --lat 25 5 \
  --altimetry-nc /path/to/altimetry_2022.nc \
  --swh-weight 1.0
```

`--swh-weight` defaults to `0.0`, which loads and reports the observations
without adding them to the training objective. A positive value adds an
observation-count-normalized SWH Huber loss with a fixed 1 m delta. Only one
altimetry file and continuous regions that do not cross the longitude seam are
supported per run. The same `--lon`, `--lat`, and `--altimetry-nc` arguments are
available in `inference_jax_from_source.py`; its summary reports prediction and
spectrum-label RMSE, MAE, bias, and count against the same observed points.
Altimetry is attached to cached batches at runtime and is not stored in the
source cache, so changing or updating the observation file does not rebuild the
expensive spectrum/forcing cache.

## Repository Structure

```
configs/               JAX gin configuration files
dataloader_source_jax.py
dataset_source_jax.py
train_jax.py           Training entry point
inference_jax_from_source.py
inference_E2E_jax.py
networks_jax/          Flax NNX network modules + PyTorch weight conversion
neuralwave_jax/        Core model architecture (gin-configurable)
physics_jax/           Differentiable wave physics (flux, integrator, tendencies)
inference/             JAX inference core and streaming pipeline
training/              Training loop, optimizer, distributed SPMD
utils/                 Distributed helpers, logging, normalization utilities
configs/               Standard gin configs
examples/              Demo shell scripts and sample data
```

## PyTorch Checkpoint Interoperability

NeuralSWM can load weights from PyTorch checkpoints trained with the original NeuralWave framework. Use `networks_jax/conversion.py` and `neuralwave_jax.architecture.load_converted_weights` to transfer parameters into a JAX model:

```python
from neuralwave_jax.architecture import create_jax_model_from_gin, load_converted_weights

model = create_jax_model_from_gin("configs/model_mlpParam_c5_sdnEmb2_NNTend_sampling.gin")
model = load_converted_weights(model, "path/to/torch_checkpoint.pt")
```

## Contact

- **Author**: Gary Yang
- **Email**: yanggy25@mail2.sysu.edu.cn
- **GitHub**: [@GaryYang77](https://github.com/GaryYang77)
