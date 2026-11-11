# NeuralSWM: Neural Spectral Wave Model

**NeuralSWM** is a hybrid physics-AI framework for ocean wave modeling, implemented in [JAX](https://github.com/google/jax). It combines data-driven neural parameterizations with a differentiable surface wave dynamics solver, enabling end-to-end training and inference on spectral wave models.

NeuralSWM builds on the framework introduced in
[Yang et al. (2026)](https://doi.org/PAPER_DOI), with further JAX-based
computational improvements and support for year-long global simulations.
The original PyTorch implementation and paper checkpoints are available
[here](https://github.com/GaryYang77/Physics-embedded-Neural-Spectral-Wave-Model).

The framework covers the full modeling pipeline: raw ERA5 data ingestion, wave spectrum normalization, neural model training (single-device and distributed SPMD), source-term inference, and end-to-end streaming inference.

<p align="center">
  <img src="assets/model_framework.webp" width="1000"
       alt="NeuralSWM framework combining wave propagation with learned source terms">
</p>

*Model framework from Yang et al. (2026): numerical wave
propagation coupled with a learned source-term parameterization.*

## Global simulation

[![NeuralSWM global simulation compared with ERA5](assets/global_simulation_poster.webp)](assets/global_simulation_preview.mp4)

*Year-long global simulation in 2023: ERA5 (left) and NeuralSWM (right),
showing significant wave height, mean wave direction and mean wave period
from top to bottom.*

## Requirements

- Python 3.10+
- JAX / jaxlib 0.6.2 (CPU or CUDA 12 on Linux/WSL)
- See [requirements.txt](requirements.txt) for the full dependency list

> **Platform note**: Use Linux or WSL2 for NVIDIA GPU execution. The pinned
> dependency stack is verified on Linux/WSL; native Windows installation is
> not verified.

## Installation

```bash
git clone https://github.com/GaryYang77/NeuralSWM.git
cd NeuralSWM
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For NVIDIA GPUs on Linux/WSL2, install the CUDA 12 extras in the same
environment, keeping the JAX version pinned:

```bash
python -m pip install "jax[cuda12]==0.6.2"
python -c "import jax; print(jax.devices('gpu'))"
```

This installs the CUDA user-space libraries; a compatible NVIDIA driver is
required. See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for driver requirements and CUDA troubleshooting. The base installation above
supports CPU execution.

## Quick Start

### Run the pretrained model

The repository includes the pretrained checkpoint
[`case_c9_dist_260515`](examples/well_trained_checkpoints/case_c9_dist_260515),
its matching [Gin configuration](configs/model_mlpParam_c5_sdnEmb2_NNTend.gin),
and a regional ERA5 demo dataset in `examples/data/`. No training is needed
to run the end-to-end example:

```bash
bash examples/demo_infer_e2e_jax.sh
```

The demo advances the wave spectrum using `physics_jax` and writes SWH, MWD
and MWP outputs to `examples/outputs/demo_infer_e2e_jax/`. It uses spectra from
`examples/data/wave_spectrum_nc_2022_demo/` and wave/wind forcing files from
`examples/data/environ_forcings/`.

To exercise the distributed entry point on one device:

```bash
bash examples/demo_infer_e2e_jax_dist.sh --mesh-shape 1
```

Its output directory is `examples/outputs/demo_infer_e2e_jax_dist/`.
Both scripts accept `--checkpoint-dir` and `--results-dir`; use a checkpoint
compatible with the configuration selected by the script.

### Train and run source inference

The training demo creates a separate checkpoint under
`examples/outputs/demo_train_jax/`. The source-inference demo uses that
training output (`best_checkpoint`) and its sampling configuration:

```bash
bash examples/demo_train_jax_from_source.sh
bash examples/demo_infer_from_source_jax.sh
```

Source-inference outputs are written to
`examples/outputs/demo_infer_from_source_jax/`.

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

For questions, please contact luwf6@sysu.edu.cn, yanggy25@mail2.sysu.edu.cn.
