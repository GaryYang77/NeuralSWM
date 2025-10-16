# NeuralWave

**✅ Stable Release**: This project has reached a stable development stage with fully functional pipelines.

NeuralWave is a neural network-based wave prediction system that combines deep learning architectures with wave physics modeling. The project leverages the [WADEN (Wave Differentiable propagator Engine)](https://github.com/GaryYang77/waden.git) library for wave propagation modeling and physics-based computations.

## Project Overview

NeuralWave implements various neural network architectures for wave prediction and analysis, including:

- **Custom UNet**: Flexible depth-customizable U-Net architecture for spatial wave prediction
- **CNN Fusion Models**: Convolutional neural networks with fusion mechanisms
- **MLP Models**: Multi-layer perceptron implementations
- **Parameter-Split Models**: Specialized architectures for wave parameter prediction

The system supports both training and inference workflows with comprehensive data processing, visualization, and evaluation capabilities.

## Key Features

- 🌊 **Wave Physics Integration**: Built on top of [WADEN](https://github.com/GaryYang77/waden.git), a wave differentiable propagator engine
- 🧠 **Multiple Model Architectures**: Support for UNet, CNN, MLP, and custom architectures with feature embedding
- ⚡ **High Performance Computing**: Optimized for GPU training with CUDA support, model compilation, and HPC optimizations
- 🔬 **Automated Experiment Pipeline**: Complete experiment management system with automated hyperparameter optimization
- 📊 **Comprehensive Evaluation**: Built-in metrics calculation and advanced visualization tools
- 🔧 **Flexible Configuration**: Gin-based configuration system for easy experimentation
- 📈 **Training Monitoring**: Integration with Weights & Biases for experiment tracking
- 🚀 **Scalable Inference**: Optimized inference engine with batch processing and visualization capabilities

## Dependencies

### Core Dependencies
- Python 3.8+
- PyTorch 2.5.1+
- NumPy 2.3.2+
- xarray 2023.6.0+
- matplotlib 3.10.6+
- gin-config 0.5.0+
- scikit-learn 1.7.1+

### Full Requirements
See `requirements.txt` for complete dependency list:

```bash
pip install -r requirements.txt
```

### HPC Environment
For high-performance computing environments, the project includes optimized WADEN modules (`waden_hpc/`) that provide compilation-friendly implementations for better performance on HPC clusters.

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
│   ├── architecture.py   # Model architectures and framework
│   ├── encoders.py      # Encoder implementations
│   ├── decoders.py      # Decoder implementations
│   ├── embeddings.py    # Feature embedding modules
│   ├── parameterizations.py # Physics parameterizations
│   └── transforms.py    # Data transformation utilities
├── networks/            # Network implementations
│   ├── unet_custom.py   # Custom UNet architecture
│   └── unet_advanced.py # Advanced UNet variants
├── experiments/         # Automated experiment management system
│   ├── featureEmb_cnnfusion_epm.sh     # Feature embedding experiments
│   ├── featureEmb_mlp_epm.sh           # MLP feature experiments
│   ├── network_epm.sh                  # Network architecture comparison
│   └── lr_epm.sh                       # Learning rate optimization
├── HPC/                # High-performance computing optimizations
│   ├── prefetcher.py   # CUDA stream data prefetching
│   └── consume_monitor.py # Resource monitoring
├── waden/              # WADEN wave engine (Inherited from https://github.com/GaryYang77/waden.git)
├── waden_hpc/          # HPC-optimized WADEN version for compilation
├── model_configs/      # Model configuration files
│   ├── featureEmb_cnnfusion_epm/  # CNN fusion experiment configs
│   ├── featureEmb_mlp_epm/        # MLP experiment configs
│   └── network_epm/               # Network comparison configs
├── scripts/            # Training and inference scripts
├── utils/              # Utility functions
├── train.py           # Main training script
├── inference.py       # Standard inference script
├── visualization.py   # Advanced visualization tools
├── model_info.py      # Model analysis and information tools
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
    --data_path "./data/your_dataset.nc" \
    --config_file "./model_configs/model_unet.gin" \
    --save_dir "./saved_models/my_model" \
    --epochs 100 \
    --batch_size 16 \
    --learning_rate 1e-3
```

### 2. Running Inference

Use the inference script:

```bash
# Basic inference
bash scripts/run_infer.sh

# Inference with custom parameters
bash scripts/run_infer.sh \
    --data_path "./data/validation_data.nc" \
    --model_path "./saved_models/my_model/best_model.pth" \
    --config_file "./model_configs/model_unet.gin" \
    --results_dir "./results/my_experiment"
```

### 3. Direct Python Usage

You can also run training and inference directly with Python:

```bash
# Training
python train.py --config-file model_configs/model_cnnfusion.gin --data-path data/train.nc

# Standard Inference
python inference.py --data-path data/test.nc --config-file model_configs/model_cnnfusion.gin --model-path saved_models/best_model.pth --results-dir ./results

# Scalable Inference (Optimized)
python inference_compile.py --data-path data/test.nc --config-file model_configs/model_cnnfusion.gin --model-path saved_models/best_model.pth --results-dir ./results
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
```

## Shell Script Parameters

### Training Script (`run_train.sh`)

Key parameters you can modify:
- `--data_path`: Path to training dataset (.nc file)
- `--config_file`: Model configuration file (.gin)
- `--save_dir`: Directory to save trained models
- `--epochs`: Number of training epochs
- `--batch_size`: Training batch size
- `--learning_rate`: Learning rate for optimization
- `--device`: CUDA device (e.g., "cuda:0", "cuda:1")

### Inference Script (`run_infer.sh`)

Key parameters you can modify:
- `--data-path`: Path to validation/test dataset (.nc file)
- `--model-path`: Path to trained model (.pth file)
- `--config-file`: Model configuration file (.gin)
- `--results-dir`: Output directory for results
- `--lead-time`: Prediction lead time (default: 48)
- `--batch-size`: Inference batch size (default: 8)
- `--sample-indices`: Sample indices to process (e.g., "0:1000:10" or "0,100,200")
- `--viz-samples`: Sample indices for detailed visualization
- `--compile`: Enable model compilation for optimization (default: true)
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
- `model_cnnfusion.gin`: CNN fusion model configuration
- `model_mlp.gin`: MLP model configuration  
- `model_unetlightParam.gin`: Lightweight UNet model configuration
- `default_config.gin`: Default configuration template

### Experiment-Specific Configurations
- `featureEmb_cnnfusion_epm/`: CNN fusion feature embedding experiment configs
  - `model_cnnfusionParam_c0.gin` to `model_cnnfusionParam_c5.gin`
- `featureEmb_mlp_epm/`: MLP feature embedding experiment configs
- `network_epm/`: Network architecture comparison configs
- `featureEmb_cnnfusion_nowaden_epm/`: CNN experiments without WADEN integration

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
```

- **CUDA Stream Prefetching**: Overlaps data transfer with model computation
- **Memory Optimization**: Efficient GPU memory management for large models
- **Resource Monitoring**: Real-time tracking of GPU utilization and memory usage

### Model Analysis and Debugging

```bash
# Get comprehensive model information
python model_info.py --config-file model_configs/model_cnnfusion.gin --model-path saved_models/best_model.pth

# Analyze model parameters and architecture
python -c "
import torch
from neuralwave import NeuralWave
model = NeuralWave()
print(f'Total parameters: {sum(p.numel() for p in model.parameters()):,}')
"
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