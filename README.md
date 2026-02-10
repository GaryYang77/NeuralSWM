# NeuralWave

**✅ Stable Release**: This project has reached a stable development stage with fully functional pipelines.

NeuralWave is a neural network-based wave prediction system that combines deep learning architectures with wave physics modeling. The project leverages the [WADEN (Wave Differentiable propagator Engine)](https://github.com/GaryYang77/waden.git) library for wave propagation modeling and physics-based computations.

## Project Overview

NeuralWave implements a modular neural network framework for spectral wave prediction and analysis, featuring:

- **Modular Architecture**: Encoder-Decoder framework with configurable physics parameterizations
- **Neural Tendencies**: Neural network-based tendency calculations for theta (direction) and wavenumber evolution
- **MLP Parameterization**: Multi-layer perceptron for learning source/sink terms from wind and bathymetry
- **Custom UNet**: Flexible depth-customizable U-Net architecture for spatial wave prediction
- **CNN Fusion Models**: Convolutional neural networks with feature fusion mechanisms
- **Physics-Informed Integration**: Seamless integration with WADEN physics engine for realistic wave propagation

The system supports both training and inference workflows with comprehensive data processing, visualization, and evaluation capabilities for spectral wave parameters (SWH, MWD, MWP).

## Key Features

- 🌊 **Wave Physics Integration**: Built on top of [WADEN](https://github.com/GaryYang77/waden.git), a wave differentiable propagator engine with HPC-optimized version
- 🧠 **Multiple Model Architectures**: Support for UNet, CNN, MLP, and custom architectures with neural tendency modules
- ⚡ **High Performance Computing**: Optimized for GPU training with CUDA stream prefetching, model compilation, and TF32 acceleration
- 🔬 **Automated Experiment Pipeline**: Complete experiment management system with automated hyperparameter optimization and resume capability
- 📊 **Comprehensive Evaluation**: Built-in metrics calculation (MSE, MAE, R²) and advanced visualization tools (1500+ lines)
- 🔧 **Flexible Configuration**: Gin-based configuration system with 15+ predefined model configurations
- 📈 **Training Monitoring**: Integration with Weights & Biases for experiment tracking and reproducibility (seed control)
- 🚀 **Scalable Inference**: Optimized inference engine with PyTorch 2.0 compilation and CUDA Graph optimization
- 🎯 **Sparse Data Support**: Support for sparse spectral data training with configurable mask densities

## Dependencies

### Core Dependencies
- Python 3.8+
- PyTorch 2.5.1+ (with TF32 acceleration support)
- NumPy 2.3.2+
- xarray 2023.6.0+
- matplotlib 3.10.6+
- gin-config 0.5.0+
- scikit-learn 1.7.1+
- scipy 1.16.1+
- pandas 2.3.2+
- seaborn 0.13.2+
- tqdm 4.66.5+

### Full Requirements
See `requirements.txt` for complete dependency list:

```bash
pip install -r requirements.txt
```

### HPC Environment
For high-performance computing environments, the project includes optimized WADEN modules (`waden_hpc/`) that provide compilation-friendly implementations with:
- Physics calculation components (wave number solver, group velocity calculator)
- Flux calculation modules (QUICKEST scheme, theta/wavenumber flux)
- Boundary processing for wave propagation
- Custom tendency integrators

## WADEN Integration

This project heavily relies on the **WADEN (Wave Differentiable propagator Engine)** library, which is included in the `waden/` and `waden_hpc/` directories. WADEN is an open-source wave propagation modeling engine that provides:

- Physics-based wave propagation calculations
- Differentiable wave operators for neural network integration
- High-performance computing optimizations
- Comprehensive wave physics validation

For detailed information about WADEN, including validation studies and technical documentation, please visit the [WADEN GitHub repository](https://github.com/GaryYang77/waden.git).

## Project Structure

```
NeuralWave/
├── neuralwave/           # Core neural network modules
│   ├── architecture.py   # Model architectures (NeuralWave main class)
│   ├── encoders.py      # Encoder implementations
│   ├── decoders.py      # Decoder implementations
│   ├── embeddings.py    # Feature embedding modules (SDN embedding)
│   ├── mappers.py       # Feature mapping utilities
│   ├── interfaces.py    # Module interfaces and protocols
│   ├── parameterizations.py # Physics parameterizations (MLP, CNN)
│   └── transforms.py    # Data transformation utilities
├── networks/            # Network implementations
│   ├── mlp_custom.py    # Configurable MLP with LayerNorm
│   ├── unet_custom.py   # Custom UNet architecture
│   └── unet_advanced.py # Advanced UNet variants
├── experiments/         # Automated experiment management system
│   ├── featureEmb_cnnfusion_epm.sh     # CNN fusion feature experiments
│   ├── featureEmb_mlp_epm.sh           # MLP feature experiments
│   ├── sparse_spectra_epm.sh           # Sparse spectral data experiments
│   ├── sparse_spectra_mlp_epm.sh       # Sparse MLP experiments
│   ├── network_epm.sh                  # Network architecture comparison
│   └── lr_epm.sh                       # Learning rate optimization
├── HPC/                # High-performance computing optimizations
│   ├── prefetcher.py   # CUDA stream data prefetching (overlaps data transfer)
│   └── consume_monitor.py # Resource monitoring (GPU memory/utilization)
├── waden/              # WADEN wave engine (from https://github.com/GaryYang77/waden.git)
├── waden_hpc/          # HPC-optimized WADEN modules
│   ├── physics_calculation.py  # Wave number solver, group velocity
│   ├── flux_calculation.py     # QUICKEST flux, theta/wavenumber flux
│   ├── tendencies.py           # Neural tendency modules
│   ├── integrator.py           # Model advance integrator
│   └── boundary_process.py     # Absorbing boundary conditions
├── model_configs/      # Gin configuration files (15+ configs)
│   ├── model_mlpParam_c5_sdnEmb2_NNTend.gin  # Neural tendency MLP
│   ├── model_cnnfusion.gin     # CNN fusion model
│   ├── model_mlp.gin           # MLP model
│   ├── model_unetlightParam.gin  # Lightweight UNet
│   └── [experiment configs]/   # Experiment-specific configs
├── sparse_masks/       # Sparse mask files for training
├── scripts/            # Training and inference shell scripts
│   ├── run_train.sh           # Training launcher
│   ├── run_train_from_source.sh  # Source data training
│   ├── run_infer.sh           # Inference launcher
│   └── run_infer_regions.sh   # Regional inference
├── utils/              # Utility functions
│   ├── logger.py       # Logging utilities
│   └── utils.py        # Wave parameter calculations
├── train.py           # Main training (with seed control, freeze options)
├── train_wandb.py     # Training with W&B integration
├── inference.py       # Inference with TF32 & CUDA Graph
├── inference_compile.py # Compiled inference engine
├── visualization.py   # Advanced visualization (1500+ lines)
├── dataset.py         # Dataset classes (lazy loading, sparse mask)
└── requirements.txt   # Python dependencies
```

## Quick Start

### 1. Training a Model

Use the provided shell script for training:

```bash
# Basic training with default parameters
bash scripts/run_train.sh

# Training with custom parameters
bash scripts/run_train.sh \
    --data-path "./data/your_dataset.nc" \
    --config-file "./model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin" \
    --save-dir "./saved_models/my_model" \
    --epochs 100 \
    --batch-size 16 \
    --learning-rate 1e-3
```

### 2. Running Inference

Use the inference script:

```bash
# Basic inference
bash scripts/run_infer.sh

# Inference with custom parameters
bash scripts/run_infer.sh \
    --data-path "./data/validation_data.nc" \
    --model-path "./saved_models/my_model/best_model.pth" \
    --config-file "./model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin" \
    --results-dir "./results/my_experiment"
```

### 3. Direct Python Usage

You can also run training and inference directly with Python:

```bash
# Training
python train.py --config-file model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin --data-path data/train.nc

# Standard Inference
python inference.py --data-path data/test.nc --config-file model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin --model-path saved_models/best_model.pth --results-dir ./results

# Scalable Inference (Optimized)
python inference_compile.py --data-path data/test.nc --config-file model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin --model-path saved_models/best_model.pth --results-dir ./results
```

### 4. Automated Experiments

Run comprehensive experiments using the automated pipeline:

```bash
# Feature embedding experiments with CNN fusion
bash experiments/featureEmb_cnnfusion_epm.sh

# Network architecture comparison
bash experiments/network_epm.sh

# Learning rate optimization
bash experiments/lr_epm.sh

# MLP feature embedding experiments
bash experiments/featureEmb_mlp_epm.sh

# Sparse spectral data experiments
bash experiments/sparse_spectra_epm.sh
```

## Shell Script Parameters

### Training Script (`run_train.sh`)

Key parameters you can modify:
- `--data-path`: Path to training dataset (.nc file)
- `--config-file`: Model configuration file (.gin)
- `--save-dir`: Directory to save trained models
- `--lead-time`: Prediction lead time steps (default: 3)
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Training batch size (default: 8)
- `--learning-rate`: Learning rate for optimization (default: 5e-4)
- `--patience`: Early stopping patience (default: 10)
- `--device`: CUDA device (e.g., "cuda:0", "cuda:1")
- `--num-workers`: DataLoader worker threads (default: 8)
- `--seed`: Random seed for reproducibility (default: 42)
- `--deterministic`: Enable deterministic mode for full reproducibility
- `--freeze-classes`: Module classes to freeze (e.g., "NeuralThetaTendency,NeuralKTendency")
- `--freeze-attr`: Specific attribute to freeze within modules (e.g., "mlp")
- `--sparse-mask-path`: Path to sparse mask file for sparse training
- `--rescale-forcings`: Use rescaled forcing values
- `--norm-stats-path`: Path to normalization statistics JSON file
- `--checkpoint`: Resume training from checkpoint

### Inference Script (`run_infer.sh`)

Key parameters you can modify:
- `--data-path`: Path to validation/test dataset (.nc file)
- `--model-path`: Path to trained model (.pth file)
- `--config-file`: Model configuration file (.gin)
- `--results-dir`: Output directory for results
- `--lead-time`: Prediction lead time (default: 48)
- `--batch-size`: Inference batch size (default: 8)
- `--device`: CUDA device (default: "cuda:0")
- `--sample-indices`: Sample indices to process (e.g., "0:1000:10" or "0,100,200")
- `--viz-samples`: Sample indices for detailed visualization
- `--save-spectra-samples`: Samples to save spectra (default: "0,40")
- `--compile`: Enable PyTorch 2.0 model compilation (default: true)
- `--rescale-forcings`: Use raw normalized forcing values
- `--norm-stats-path`: Path to normalization statistics JSON file

### Scalable Inference Engine

The `inference_compile.py` script provides additional capabilities:
- **Batch Processing**: Efficient processing of large datasets
- **Model Compilation**: PyTorch 2.0 compilation for faster inference
- **Advanced Visualizations**: Comprehensive result analysis and plotting
- **Progress Monitoring**: Real-time inference progress tracking
- **Memory Optimization**: Efficient memory usage for large-scale inference

## Configuration

The project uses Gin configuration files for flexible model setup. Configuration files are located in `model_configs/`:

### Base Configurations
- `model_mlpParam_c5_sdnEmb2_NNTend.gin`: MLP with neural tendencies (recommended)
- `model_mlpParam_c5_sdnEmb2.gin`: MLP with SDN embedding
- `model_mlpParam_c6.gin`: Enhanced MLP parameterization
- `model_cnnfusion.gin`: CNN fusion model configuration
- `model_mlp.gin`: Basic MLP model configuration  
- `model_unetlightParam.gin`: Lightweight UNet model configuration
- `default_config.gin`: Default configuration template

### Neural Tendency Configurations
The neural tendency system allows learning of theta (direction) and wavenumber tendencies:
- `tendencies.NeuralThetaTendency`: Neural network for directional refraction
- `tendencies.NeuralKTendency`: Neural network for wavenumber evolution
- Configurable intra-batch blocking for memory optimization

### Experiment-Specific Configurations
- `featureEmb_cnnfusion_epm/`: CNN fusion feature embedding experiments (c0-c5)
- `featureEmb_mlp_epm/`: MLP feature embedding experiments
- `featureEmb_cnnfusion_nowaden_epm/`: CNN experiments without WADEN
- `featureEmb_mlp_nowaden_epm/`: MLP experiments without WADEN
- `network_epm/`: Network architecture comparison configs

### Configuration Features
- **Modular Design**: Separate configurations for different model architectures
- **Feature Embedding Control**: Configurable feature embedding strategies
- **Physics Integration**: Toggle WADEN physics integration on/off
- **Training Parameters**: Comprehensive training hyperparameter control
- **Device Management**: Automatic GPU/CPU device selection

## Data Format

The system expects input data in NetCDF (.nc) format with appropriate wave variables and metadata. The data should include:

- Wave height fields
- Wave direction information
- Temporal coordinates
- Spatial coordinates (latitude, longitude)

## Output and Results

Training and inference generate comprehensive outputs:

### Training Outputs
- **Model Checkpoints**: Saved in `saved_models/` with automatic best model selection
- **Training Logs**: Detailed progress and metrics during training
- **Validation Metrics**: Real-time validation performance tracking
- **Configuration Snapshots**: Saved gin configurations for reproducibility

### Inference Outputs
- **Prediction Results**: Wave parameter predictions (SWH, MWD, MWP) in NetCDF format
- **Integral Parameters**: Efficiently computed integrated wave parameters
- **Sample Spectra**: Detailed spectral data for selected samples
- **Performance Metrics**: Comprehensive evaluation metrics (MSE, MAE, R²)
- **Advanced Visualizations**: Multi-panel wave field comparisons and error analysis

### Experiment Management
- **Automated Results**: Complete experiment tracking with timestamped results
- **Comparative Analysis**: Cross-experiment performance comparison
- **Status Tracking**: Resume capability for interrupted experiments
- **Resource Monitoring**: GPU memory and compute utilization tracking

## Development Status

**✅ Stable Release**: This project has reached a stable development stage with comprehensive features:

### Recently Completed Features

- ✅ **Automated Experiment Pipeline**: Complete experiment management system with resume capability
- ✅ **Scalable Inference Engine**: Optimized inference with model compilation and batch processing
- ✅ **Advanced Visualization Tools**: Comprehensive result analysis and plotting capabilities
- ✅ **HPC Optimizations**: High-performance computing modules for efficient training and inference
- ✅ **Feature Embedding System**: Flexible feature embedding strategies for improved model performance
- ✅ **Configuration Management**: Extensive gin-based configuration system with experiment-specific configs
- ✅ **Model Analysis Tools**: Comprehensive model information and parameter analysis utilities

### Active Development Areas

- 🔄 **Model Architecture Enhancements**: Continuous improvements to neural network architectures
- 🔄 **Performance Optimization**: Further optimizations for large-scale deployments
- 🔄 **Documentation Enhancement**: Expanding user guides and API documentation
- 🔄 **Integration Improvements**: Enhanced WADEN physics engine integration

### Experiments Module Status: ✅ Production Ready

The `experiments/` directory now contains a fully functional automated experiment management system that provides:

- ✅ **Automated Hyperparameter Optimization**: Complete parameter sweep capabilities
- ✅ **Feature Engineering Comparison**: Systematic feature embedding strategy evaluation
- ✅ **Network Architecture Comparison**: Comprehensive architecture benchmarking
- ✅ **Experiment Resume Capability**: Robust checkpoint system for interrupted experiments
- ✅ **Resource Management**: Efficient GPU utilization and memory management
- ✅ **Results Tracking**: Automated experiment logging and result organization

**Status**: Production-ready with comprehensive testing and validation.

## Advanced Features

### High-Performance Computing (HPC) Support

NeuralWave includes specialized HPC modules for optimal performance on computing clusters:

```bash
# HPC-optimized modules
HPC/
├── prefetcher.py      # CUDA stream data prefetching for accelerated training
└── consume_monitor.py # Real-time resource monitoring and optimization

waden_hpc/
├── physics_calculation.py  # Wave number solver, group velocity calculator
├── flux_calculation.py     # QUICKEST flux scheme, theta/wavenumber flux
├── tendencies.py           # Neural tendency modules (NeuralThetaTendency, NeuralKTendency)
├── integrator.py           # Model advance integrator with SimpleStotIntegrator
└── boundary_process.py     # Absorbing boundary conditions
```

- **CUDA Stream Prefetching**: Overlaps data transfer with model computation for faster training
- **TF32 Acceleration**: Enabled via `torch.set_float32_matmul_precision('high')` for Tensor Core GPUs
- **Memory Optimization**: Efficient GPU memory management with intra-batch blocking
- **Resource Monitoring**: Real-time tracking of GPU utilization and memory usage
- **Model Compilation**: PyTorch 2.0 compilation with `reduce-overhead` mode

### Sparse Data Training

NeuralWave supports training with sparse spectral observations:

```bash
# Generate sparse masks with different densities
python generate_sparse_mask.py --density 10 --seed 42
python generate_sparse_mask.py --density 30 --seed 42
python generate_sparse_mask.py --density 100 --seed 42

# Train with sparse mask
python train.py \
    --config-file model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin \
    --data-path data/train.nc \
    --sparse-mask-path sparse_masks/sparse_mask_density30_seed42.nc
```

Sparse mask experiments are available in:
- `experiments/sparse_spectra_epm.sh`: Sparse spectral experiments
- `experiments/sparse_spectra_mlp_epm.sh`: Sparse MLP experiments

### Reproducibility

Full reproducibility support with seed control:

```bash
# Training with deterministic mode
python train.py \
    --config-file model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin \
    --data-path data/train.nc \
    --seed 42 \
    --deterministic
```

The seed controls:
- Python random module
- NumPy random state
- PyTorch random generators (CPU and CUDA)
- cuBLAS deterministic operations
- DataLoader worker seeds

### Module Freezing

Freeze specific modules during training for transfer learning:

```bash
# Freeze neural tendency modules
python train.py \
    --config-file model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin \
    --data-path data/train.nc \
    --freeze-classes "NeuralThetaTendency,NeuralKTendency" \
    --freeze-attr "mlp"
```

### Batch Processing and Scalability

The scalable inference engine supports efficient processing of large datasets:

```bash
# Process specific sample ranges
python inference_compile.py \
    --data-path large_dataset.nc \
    --config-file model_configs/model_cnnfusion.gin \
    --model-path saved_models/best_model.pth \
    --sample-indices "0:10000:100" \
    --batch-size 32 \
    --results-dir ./large_scale_results
```

### Visualization and Analysis

Advanced visualization capabilities for comprehensive result analysis:

- **Multi-panel Wave Field Visualizations**: Side-by-side comparison of predictions vs. observations
- **Error Distribution Analysis**: Detailed error statistics and spatial distribution
- **Time Series Analysis**: Temporal evolution of wave parameters
- **Performance Metrics**: Comprehensive evaluation with R², MSE, MAE, and custom wave metrics

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or enable gradient checkpointing
2. **Slow Training**: Enable model compilation with `--compile` flag
3. **Configuration Errors**: Validate gin files with `gin.parse_config_file()`

### Performance Tips

- Use model compilation for faster inference: `--compile` flag
- Enable CUDA stream prefetching for training acceleration
- Use appropriate batch sizes based on available GPU memory
- Monitor resource usage with built-in HPC monitoring tools

## Contact

- **Author**: Gary Yang
- **Email**: yanggy25@mail2.sysu.edu.cn
- **GitHub**: [@GaryYang77](https://github.com/GaryYang77)

---

**Note**: For detailed information about the underlying wave physics and WADEN engine validation, please refer to the [WADEN repository](https://github.com/GaryYang77/waden.git).