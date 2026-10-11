#!/bin/bash

# Neural Wave JAX Distributed Training (source data) Script
# Usage: bash scripts/run_train_from_source_jax_dist.sh [options]
#
# This script calls train_jax.py with --mesh-shape to enable
# SPMD distributed training across multiple devices.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

# Default configuration (edit as needed)
SPECTRUM_DIR="../WaveDataProcess/data/Global_clipped2/wave_spectrum_nc_2022"
WAVE_NC="../WaveDataProcess/data/ERA5_2022_wave_global.nc"
WIND_NC="../WaveDataProcess/data/ERA5_2022_wind_global.nc"
LON_MIN=""
LON_MAX=""
LAT_MIN=""
LAT_MAX=""
ALTIMETRY_NC=""
SWH_WEIGHT=0.0
START_DATE="2022-01-01 00:00:00"
END_DATE="2022-12-31 23:00:00"
CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend.gin"
SAVE_DIR="../saved_models_jax/case_c9_dist_global_0427_resume"

LEAD_TIME=3
LEAD_TIME_LOSS_INTERVAL=1
SAMPLE_INTERVAL=6
BATCH_SIZE=2
EPOCHS=200
LEARNING_RATE=5e-4
LR_STEP_SIZE=20
LR_GAMMA=0.5
PATIENCE=40
TRAIN_SPLIT_RATIO=0.9
NUM_WORKERS=4
SPEC_NORM_PATH="../WaveDataProcess/normalization_params/freq_wise_norm_global_SouthChinaSea_2023.nc"
INPUT_NORM_PATH=""
CHECKPOINT_DIR="../saved_models_jax/case_c9_dist_global/best_checkpoint"
CHECKPOINT_LEVEL="${CHECKPOINT_LEVEL:-per_phase}"
CACHE_ROOT=""
NO_SOURCE_CACHE=false
DEVICE_PREFETCH_BUFFER=2

SEED=16
PYTHON_BIN="${PYTHON_BIN:-python}"

# Distributed-specific defaults
MESH_SHAPE="${MESH_SHAPE:-1,2,2}"
MESH_AXES=""

print_help() {
    echo "Neural Wave JAX Distributed Training (source data) Script"
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --spectrum-dir PATH        Spectrum root dir (GRIB/NC)"
    echo "  --wave-nc PATH             ERA5 wave NetCDF path"
    echo "  --wind-nc PATH             ERA5 wind NetCDF path"
    echo "  --lon MIN MAX              Optional continuous longitude bounds"
    echo "  --lat A B                  Optional latitude bounds (either order)"
    echo "  --altimetry-nc PATH        Optional single altimetry NetCDF"
    echo "  --swh-weight FLOAT         Altimetry Huber-loss weight (default: 0.0)"
    echo "  --start-date STRING        Start datetime"
    echo "  --end-date STRING          End datetime"
    echo "  --config-file PATH         JAX gin config file"
    echo "  --save-dir PATH            Directory to save JAX checkpoints"
    echo "  --lead-time N              Lead time (default: 3)"
    echo "  --lead-time-loss-interval N Supervise every N rollout steps (default: 1)"
    echo "  --sample-interval N        Hours between sample start times (default: 1)"
    echo "  --batch-size N             Batch size (default: 8)"
    echo "  --epochs N                 Epochs (default: 200)"
    echo "  --learning-rate FLOAT      Learning rate (default: 5e-4)"
    echo "  --lr-step-size N           LR decay period in epochs (default: 20)"
    echo "  --lr-gamma FLOAT           LR decay factor (default: 0.5)"
    echo "  --patience N               Early stopping patience (default: 40)"
    echo "  --train-split-ratio FLOAT  Train/val split ratio (default: 0.9)"
    echo "  --num-workers N            Loader workers (default: 8)"
    echo "  --spec-norm-path PATH      Spatial per-frequency spectrum normalization NetCDF"
    echo "  --input-norm-path PATH     Parameterization input normalization JSON"
    echo "  --checkpoint-dir PATH      Warm-start model weights; optimizer/LR start fresh"
    echo "  --checkpoint-level LEVEL   Integrator rematerialization level (default: per_phase)"
    echo "  --cache-root PATH          Source-data cache root override"
    echo "  --no-source-cache          Disable source-data cache reuse/build"
    echo "  --device-prefetch-buffer N Staged batch prefetch buffer (default: 2)"
    echo "  --seed N                   Global seed (default: 16)"
    echo "  --mesh-shape SHAPE         Device mesh shape, e.g. '4' or '2,2' (default: 4)"
    echo "  --mesh-axes NAMES          Comma-separated axis names (auto-derived if omitted)"
    echo "  --python-bin PATH          Python executable (default: python)"
    echo "  -h, --help                 Show this help message"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --spectrum-dir)     SPECTRUM_DIR="$2"; shift 2 ;;
        --wave-nc)          WAVE_NC="$2"; shift 2 ;;
        --wind-nc)          WIND_NC="$2"; shift 2 ;;
        --lon)              LON_MIN="$2"; LON_MAX="$3"; shift 3 ;;
        --lat)              LAT_MIN="$2"; LAT_MAX="$3"; shift 3 ;;
        --altimetry-nc)     ALTIMETRY_NC="$2"; shift 2 ;;
        --swh-weight)       SWH_WEIGHT="$2"; shift 2 ;;
        --start-date)       START_DATE="$2"; shift 2 ;;
        --end-date)         END_DATE="$2"; shift 2 ;;
        --config-file)      CONFIG_FILE="$2"; shift 2 ;;
        --save-dir)         SAVE_DIR="$2"; shift 2 ;;
        --lead-time)        LEAD_TIME="$2"; shift 2 ;;
        --lead-time-loss-interval) LEAD_TIME_LOSS_INTERVAL="$2"; shift 2 ;;
        --sample-interval)  SAMPLE_INTERVAL="$2"; shift 2 ;;
        --batch-size)       BATCH_SIZE="$2"; shift 2 ;;
        --epochs)           EPOCHS="$2"; shift 2 ;;
        --learning-rate)    LEARNING_RATE="$2"; shift 2 ;;
        --lr-step-size)     LR_STEP_SIZE="$2"; shift 2 ;;
        --lr-gamma)         LR_GAMMA="$2"; shift 2 ;;
        --patience)         PATIENCE="$2"; shift 2 ;;
        --train-split-ratio) TRAIN_SPLIT_RATIO="$2"; shift 2 ;;
        --num-workers)      NUM_WORKERS="$2"; shift 2 ;;
        --spec-norm-path)   SPEC_NORM_PATH="$2"; shift 2 ;;
        --input-norm-path)  INPUT_NORM_PATH="$2"; shift 2 ;;
        --checkpoint-dir)   CHECKPOINT_DIR="$2"; shift 2 ;;
        --checkpoint-level) CHECKPOINT_LEVEL="$2"; shift 2 ;;
        --cache-root)       CACHE_ROOT="$2"; shift 2 ;;
        --no-source-cache)  NO_SOURCE_CACHE=true; shift ;;
        --device-prefetch-buffer) DEVICE_PREFETCH_BUFFER="$2"; shift 2 ;;
        --seed)             SEED="$2"; shift 2 ;;
        --mesh-shape)       MESH_SHAPE="$2"; shift 2 ;;
        --mesh-axes)        MESH_AXES="$2"; shift 2 ;;
        --python-bin)       PYTHON_BIN="$2"; shift 2 ;;
        -h|--help)          print_help; exit 0 ;;
        *)                  echo "Unknown option: $1"; echo "Use --help for usage information"; exit 1 ;;
    esac
done

export CUDA_VISIBLE_DEVICES=3,4,5,6
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CMD="\"$PYTHON_BIN\" train_jax.py"
CMD+=" --data-mode source"
CMD+=" --spectrum-dir \"$SPECTRUM_DIR\""
CMD+=" --wave-nc \"$WAVE_NC\""
CMD+=" --wind-nc \"$WIND_NC\""
CMD+=" --start-date \"$START_DATE\""
CMD+=" --end-date \"$END_DATE\""
CMD+=" --config-file \"$CONFIG_FILE\""
CMD+=" --lead-time $LEAD_TIME"
CMD+=" --lead-time-loss-interval $LEAD_TIME_LOSS_INTERVAL"
CMD+=" --sample-interval $SAMPLE_INTERVAL"
CMD+=" --batch-size $BATCH_SIZE"
CMD+=" --epochs $EPOCHS"
CMD+=" --learning-rate $LEARNING_RATE"
CMD+=" --lr-step-size $LR_STEP_SIZE"
CMD+=" --lr-gamma $LR_GAMMA"
CMD+=" --patience $PATIENCE"
CMD+=" --train-split-ratio $TRAIN_SPLIT_RATIO"
CMD+=" --num-workers $NUM_WORKERS"
CMD+=" --seed $SEED"
CMD+=" --checkpoint-level \"$CHECKPOINT_LEVEL\""
CMD+=" --mesh-shape \"$MESH_SHAPE\""

if [[ -n "$LON_MIN" ]]; then CMD+=" --lon $LON_MIN $LON_MAX"; fi
if [[ -n "$LAT_MIN" ]]; then CMD+=" --lat $LAT_MIN $LAT_MAX"; fi
if [[ -n "$ALTIMETRY_NC" ]]; then CMD+=" --altimetry-nc \"$ALTIMETRY_NC\""; fi
CMD+=" --swh-weight $SWH_WEIGHT"

if [[ -n "$SAVE_DIR" ]]; then CMD+=" --save-dir \"$SAVE_DIR\""; fi
if [[ -n "$SPEC_NORM_PATH" ]]; then CMD+=" --spec-norm-path \"$SPEC_NORM_PATH\""; fi
if [[ -n "$INPUT_NORM_PATH" ]]; then CMD+=" --input-norm-path \"$INPUT_NORM_PATH\""; fi
if [[ -n "$CHECKPOINT_DIR" ]]; then CMD+=" --checkpoint-dir \"$CHECKPOINT_DIR\""; fi
if [[ -n "$CACHE_ROOT" ]]; then CMD+=" --cache-root \"$CACHE_ROOT\""; fi
if [[ "$NO_SOURCE_CACHE" == true ]]; then CMD+=" --no-source-cache"; fi
if [[ -n "$DEVICE_PREFETCH_BUFFER" ]]; then CMD+=" --device-prefetch-buffer $DEVICE_PREFETCH_BUFFER"; fi
if [[ -n "$MESH_AXES" ]]; then CMD+=" --mesh-axes \"$MESH_AXES\""; fi

echo "=========================================="
echo "Neural Wave JAX Distributed Training Config"
echo "=========================================="
echo "Spectrum Dir:    $SPECTRUM_DIR"
echo "Wave NC:         $WAVE_NC"
echo "Wind NC:         $WIND_NC"
echo "Lon Bounds:      ${LON_MIN:+$LON_MIN $LON_MAX}"
echo "Lat Bounds:      ${LAT_MIN:+$LAT_MIN $LAT_MAX}"
echo "Altimetry NC:    ${ALTIMETRY_NC:-<none>}"
echo "SWH Weight:      $SWH_WEIGHT"
echo "Start Date:      $START_DATE"
echo "End Date:        $END_DATE"
echo "Config File:     $CONFIG_FILE"
echo "Save Dir:        $SAVE_DIR"
echo "Lead Time:       $LEAD_TIME"
echo "Lead-Time Loss Interval: $LEAD_TIME_LOSS_INTERVAL"
echo "Sample Interval: $SAMPLE_INTERVAL"
echo "Batch Size:      $BATCH_SIZE"
echo "Epochs:          $EPOCHS"
echo "Learning Rate:   $LEARNING_RATE"
echo "Checkpoint Lvl:  $CHECKPOINT_LEVEL"
echo "Cache Root:      ${CACHE_ROOT:-<default>}"
echo "Source Cache:    $([[ "$NO_SOURCE_CACHE" == true ]] && echo disabled || echo enabled)"
echo "Prefetch Buffer: $DEVICE_PREFETCH_BUFFER"
echo "Mesh Shape:      $MESH_SHAPE"
echo "Mesh Axes:       ${MESH_AXES:-<auto>}"
echo "Python Bin:      $PYTHON_BIN"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

eval "$CMD"
