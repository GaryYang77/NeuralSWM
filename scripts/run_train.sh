#!/bin/bash

# Neural Wave Model Training Script
# Usage: bash scripts/run_train.sh [options]

# Default configuration
DATA_PATH="./data/E2EWaveDataset_train.nc"
CONFIG_FILE="./model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="./saved_models/model_mlpParam_c5_sdnEmb2_NNTend/stage_whole"  # Auto-generated if empty

DEVICE="cuda:1"
USE_NPY=false
NPY_DATA_DIR="./data/E2EWaveDataset_train_npy/"

LEAD_TIME=3
BATCH_SIZE=8
EPOCHS=50
LEARNING_RATE=5e-4
PATIENCE=10
TRAIN_SPLIT_RATIO=0.9
NUM_WORKERS=8
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_train_norm_stats.json"
SPARSE_MASK_PATH=""
CHECKPOINT=""

# Freeze options
FREEZE_CLASSES=""   # e.g. NeuralThetaTendency,NeuralKTendency
FREEZE_ATTR="mlp"  # optional; set empty to freeze whole module

# Reproducibility
SEED=42
DETERMINISTIC=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-path)
            DATA_PATH="$2"
            shift 2
            ;;
        --npy-data-dir)
            NPY_DATA_DIR="$2"
            shift 2
            ;;
        --config-file)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --save-dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --lead-time)
            LEAD_TIME="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --learning-rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --patience)
            PATIENCE="$2"
            shift 2
            ;;
        --train-split-ratio)
            TRAIN_SPLIT_RATIO="$2"
            shift 2
            ;;
        --num-workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --use-npy)
            USE_NPY=true
            shift
            ;;
        --rescale-forcings)
            RESCALE_FORCINGS=true
            shift
            ;;
        --norm-stats-path)
            NORM_STATS_PATH="$2"
            shift 2
            ;;
        --sparse-mask-path)
            SPARSE_MASK_PATH="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --freeze-classes) 
            FREEZE_CLASSES="$2"
            shift 2 
            ;;
        --freeze-attr) 
            FREEZE_ATTR="$2"
            shift 2 
            ;;
        --seed) 
            SEED="$2"
            shift 2
            ;;
        --deterministic)
            DETERMINISTIC=true
            shift
            ;;
        -h|--help)
            echo "Neural Wave Model Training Script"
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --data-path PATH           Path to training data (.nc file)"
            echo "  --npy-data-dir PATH        Path to memory-mapped data directory"
            echo "  --config-file PATH         Path to gin configuration file"
            echo "  --save-dir PATH            Directory to save model"
            echo "  --lead-time N              Lead time for prediction (default: 3)"
            echo "  --batch-size N             Batch size (default: 8)"
            echo "  --epochs N                 Number of epochs (default: 50)"
            echo "  --learning-rate FLOAT      Learning rate (default: 5e-4)"
            echo "  --patience N               Early stopping patience (default: 10)"
            echo "  --train-split-ratio FLOAT  Train/val split ratio (default: 0.9)"
            echo "  --num-workers N            Number of data loading workers (default: 8)"
            echo "  --device DEVICE            Device (cuda:0, cuda:1, cpu, default: cuda:1)"
            echo "  --use-npy                  Use memory-mapped .npy dataset"
            echo "  --rescale-forcings         Use raw normalized forcing values"
            echo "  --norm-stats-path PATH     Path to normalization statistics JSON file"
            echo "  --sparse-mask-path PATH    Path to sparse mask .nc file (optional)"
            echo "  --checkpoint PATH          Path to checkpoint .pth to resume training"
            echo "  --freeze-classes LIST      Comma-separated class names to freeze"
            echo "  --freeze-attr NAME         Submodule attribute within class to freeze (default: network)"
            echo "  --seed N                   Global random seed (default: 42)"
            echo "  --deterministic            Enable deterministic algorithms"
            echo "  -h, --help                 Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Build command
CMD="python train.py"
CMD="$CMD --data-path \"$DATA_PATH\""
CMD="$CMD --npy-data-dir \"$NPY_DATA_DIR\""
CMD="$CMD --config-file \"$CONFIG_FILE\""
CMD="$CMD --lead-time $LEAD_TIME"
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --epochs $EPOCHS"
CMD="$CMD --learning-rate $LEARNING_RATE"
CMD="$CMD --patience $PATIENCE"
CMD="$CMD --train-split-ratio $TRAIN_SPLIT_RATIO"
CMD="$CMD --num-workers $NUM_WORKERS"
CMD="$CMD --device $DEVICE"
CMD="$CMD --norm-stats-path \"$NORM_STATS_PATH\""
CMD="$CMD --seed $SEED"

if [[ -n "$SPARSE_MASK_PATH" ]]; then
    CMD="$CMD --sparse-mask-path \"$SPARSE_MASK_PATH\""
fi

if [[ -n "$CHECKPOINT" ]]; then
    CMD="$CMD --checkpoint \"$CHECKPOINT\""
fi

if [[ ! -z "$SAVE_DIR" ]]; then
    CMD="$CMD --save-dir \"$SAVE_DIR\""
fi

if [[ "$USE_NPY" == true ]]; then
    CMD="$CMD --use-npy"
fi

if [[ "$RESCALE_FORCINGS" == true ]]; then
    CMD="$CMD --rescale-forcings"
fi

if [[ "$DETERMINISTIC" == true ]]; then
    CMD="$CMD --deterministic"
fi

# Freeze flags
if [[ -n "$FREEZE_CLASSES" ]]; then
    CMD="$CMD --freeze-classes \"$FREEZE_CLASSES\""
fi
if [[ -n "$FREEZE_ATTR" ]]; then
    CMD="$CMD --freeze-attr \"$FREEZE_ATTR\""
fi

# Print configuration
echo "=========================================="
echo "Neural Wave Model Training Configuration"
echo "=========================================="
echo "Data Path: $DATA_PATH"
echo "NPY Data Dir: $NPY_DATA_DIR"
echo "Config File: $CONFIG_FILE"
echo "Save Dir: $SAVE_DIR"
echo "Lead Time: $LEAD_TIME"
echo "Batch Size: $BATCH_SIZE"
echo "Epochs: $EPOCHS"
echo "Freeze Classes: ${FREEZE_CLASSES:-<none>}"
echo "Freeze Attr: ${FREEZE_ATTR:-<none>}"
echo "Learning Rate: $LEARNING_RATE"
echo "Patience: $PATIENCE"
echo "Train Split: $TRAIN_SPLIT_RATIO"
echo "Workers: $NUM_WORKERS"
echo "Device: $DEVICE"
echo "Use NPY: $USE_NPY"
echo "Rescale Forcings: $RESCALE_FORCINGS"
echo "Norm Stats Path: $NORM_STATS_PATH"
echo "Sparse Mask Path: ${SPARSE_MASK_PATH:-<none>}"
echo "Checkpoint: ${CHECKPOINT:-<none>}"
echo "Seed: $SEED"
echo "Deterministic: $DETERMINISTIC"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

# Execute training
eval $CMD
