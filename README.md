# NeuralWave

**NeuralWave** is a hybrid physics-AI framework for ocean wave modeling. It couples a differentiable numerical wave propagation physics core with deep neural networks to simulate the spatiotemporal evolution of full directional wave spectra. 

By embedding physical constraints—such as dispersion-governed propagation and energy conservation—into the training loop, NeuralWave preserves the fidelity of swell transport while leveraging the efficiency of deep learning for complex source-term parameterization (e.g., wind input, nonlinear interactions, and dissipation).

## 🌟 Key Features

- **Physics-AI Hybrid Architecture**: Seamlessly integrates the [WADEN](https://github.com/GaryYang77/waden.git) differentiable wave propagation engine with neural network parameterizations.
- **Full Spectral Evolution**: Predicts and evolves complete directional wave spectra, not just integrated bulk wave parameters.
- **End-to-End Online Training**: Neural source terms are trained directly through the solver's forward integration for optimal physical consistency.
- **High Performance**: Hardware-accelerated with GPU support, CUDA prefetching, TF32, and advanced model compilation.
- **Multiple Architectures**: Supports flexible model architectures including MLP, CNN, and U-Net.

## 🚀 Quick Start

### 1. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/GaryYang77/NeuralWave.git
cd NeuralWave
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Running Examples

We provide out-of-the-box shell scripts in the `examples/` directory utilizing demo data to help you get started immediately.

**Train a model from source data:**
```bash
bash examples/demo_train_from_source.sh
```

**Run standard inference:**
```bash
bash examples/demo_infer_from_source.sh
```

**Run end-to-end streaming inference:**
```bash
bash examples/demo_infer_e2e.sh
```

*Sample outputs will be generated in `examples/outputs/`.*

## 📁 Repository Structure

- `neuralwave/`: Core neural network modules and architectures.
- `waden/` & `waden_hpc/`: Differentiable wave physics and HPC-optimized propagation cores.
- `model_configs/`: Gin configuration files defining model architectures and training hyper-parameters.
- `examples/`: Ready-to-use demo scripts and sample data for quick testing.

## Contact

- **Author**: Gary Yang
- **Email**: yanggy25@mail2.sysu.edu.cn
- **GitHub**: [@GaryYang77](https://github.com/GaryYang77)
