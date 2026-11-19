#!/bin/bash

# NeuralWave JAX Distributed End-to-End (E2E) Streaming Inference Script
# Usage: bash scripts/run_infer_e2e_jax_dist.sh [options]
#
# This script calls inference_E2E_jax.py with --mesh-shape to enable
# SPMD distributed inference across multiple devices.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"
START_DATE="2022-01-02 00:00:00"
END_DATE="2022-01-02 12:00:00"

CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend.gin"
CHECKPOINT_DIR="./examples/well_trained_checkpoints/case_c9_dist_260515"
RESULTS_DIR="./examples/outputs/demo_infer_e2e_jax_dist"

CHECKPOINT_TIME="2023-01-31 00:00:00"
CHECKPOINT_INI_STATE=""
IWP_SAVE_INTERVAL=1
SAVE_IWP_LABEL=true
OUTPUT_PARAMS=""
SAVE_AS="npz"
INPUT_NORM_PATH=""
PRE_CACHE_PATH=""
BUILD_PRE_CACHE=false
FORCE_REBUILD_PRE_CACHE=false
PYTHON_BIN="${PYTHON_BIN:-python}"

# Pre · Input loading
PRE_WORKERS=2              # workers preparing complete hourly inputs
PRE_QUEUE_SIZE=2           # ready hourly inputs waiting for inference
SPECTRUM_READ_WORKERS=12    # processes reading one NC spectrum (0 reads serially)
ERA5_READ_BLOCK_SIZE=24     # adjacent time steps per ERA5 field read
ERA5_PREFETCH=false        # prepare the next ERA5 window in a background process

# Infer · Device settings
MESH_SHAPE="${MESH_SHAPE:-1,1,1}"
MESH_AXES=""

# Post · Post-processing
POST_WORKERS=1             # post-processing threads (0 runs on the main thread)
POST_QUEUE_SIZE=2          # unfinished post-processing tasks, including running tasks

# Monitor
EVAL=false                 # show runtime timing and post-processing queue usage

debug_args=()

while [[ $# -gt 0 ]]; do
  case $1 in
    --spectrum-dir)         SPECTRUM_DIR="$2"; shift 2 ;;
    --wave-nc)              WAVE_NC="$2"; shift 2 ;;
    --wind-nc)              WIND_NC="$2"; shift 2 ;;
    --start-date)           START_DATE="$2"; shift 2 ;;
    --end-date)             END_DATE="$2"; shift 2 ;;
    --checkpoint-dir)       CHECKPOINT_DIR="$2"; shift 2 ;;
    --config-file)          CONFIG_FILE="$2"; shift 2 ;;
    --results-dir)          RESULTS_DIR="$2"; shift 2 ;;
    --checkpoint-time)      CHECKPOINT_TIME="$2"; shift 2 ;;
    --checkpoint-ini-state) CHECKPOINT_INI_STATE="$2"; shift 2 ;;
    --iwp-save-interval)    IWP_SAVE_INTERVAL="$2"; shift 2 ;;
    --save-iwp-label)       SAVE_IWP_LABEL=true; shift ;;
    --output-params)        OUTPUT_PARAMS="$2"; shift 2 ;;
    --save-as)              SAVE_AS="$2"; shift 2 ;;
    --input-norm-path)      INPUT_NORM_PATH="$2"; shift 2 ;;
    --pre-cache-path|--pre-cache) PRE_CACHE_PATH="$2"; shift 2 ;;
    --build-pre-cache)      BUILD_PRE_CACHE=true; shift ;;
    --force-rebuild-pre-cache) FORCE_REBUILD_PRE_CACHE=true; shift ;;
    --python-bin)           PYTHON_BIN="$2"; shift 2 ;;
    --pre-workers)          PRE_WORKERS="$2"; shift 2 ;;
    --pre-queue-size)       PRE_QUEUE_SIZE="$2"; shift 2 ;;
    --spectrum-read-workers) SPECTRUM_READ_WORKERS="$2"; shift 2 ;;
    --era5-read-block-size) ERA5_READ_BLOCK_SIZE="$2"; shift 2 ;;
    --era5-prefetch)        ERA5_PREFETCH=true; shift ;;
    --mesh-shape)           MESH_SHAPE="$2"; shift 2 ;;
    --mesh-axes)            MESH_AXES="$2"; shift 2 ;;
    --post-workers)         POST_WORKERS="$2"; shift 2 ;;
    --post-queue-size)      POST_QUEUE_SIZE="$2"; shift 2 ;;
    --eval)                 EVAL=true; shift ;;
    --no-prefetch|--no-async) debug_args+=("$1"); shift ;;
    -h|--help)
      echo "NeuralWave JAX Distributed E2E Streaming Inference"
      echo "Usage: $0 [options]"
      echo ""
      echo "Options:"
      echo "  --spectrum-dir PATH          Directory of spectrum files"
      echo "  --wave-nc PATH               Path to ERA5 wave NetCDF"
      echo "  --wind-nc PATH               Path to ERA5 wind NetCDF"
      echo "  --start-date DATETIME        Start datetime"
      echo "  --end-date DATETIME          End datetime"
      echo "  --config-file PATH           JAX gin config file"
      echo "  --checkpoint-dir PATH        JAX checkpoint directory"
      echo "  --results-dir PATH           Output directory"
      echo "  --checkpoint-time LIST       Comma-separated checkpoint timestamps"
      echo "  --checkpoint-ini-state PATH  Resume spectrum checkpoint"
      echo "  --iwp-save-interval N        Save IWP every N steps"
      echo "  --save-iwp-label             Also save label IWP"
      echo "  --output-params PARAMS       e.g. 'swh,mwd,mwp,stokes'"
      echo "  --save-as FORMAT             'nc' or 'npz'"
      echo "  --input-norm-path PATH       Input normalization stats JSON"
      echo "  --pre-cache-path PATH        E2E hourly NPZ pre-cache path (alias: --pre-cache)"
      echo "  --build-pre-cache            Build the requested E2E pre-cache before inference"
      echo "  --force-rebuild-pre-cache    Overwrite an existing E2E pre-cache when building"
      echo ""
      echo "[Pre] Input loading"
      echo "  --pre-workers N              Workers preparing hourly inputs (default: $PRE_WORKERS)"
      echo "  --pre-queue-size N           Ready inputs waiting for inference (default: $PRE_QUEUE_SIZE)"
      echo "  --spectrum-read-workers N   Processes reading one NC spectrum (default: $SPECTRUM_READ_WORKERS, 0 for serial)"
      echo "  --era5-read-block-size N     Adjacent time steps per ERA5 field read (default: $ERA5_READ_BLOCK_SIZE)"
      echo "  --era5-prefetch              Prepare the next ERA5 window in a background process"
      echo ""
      echo "[Infer] Device settings"
      echo "  --mesh-shape SHAPE           Device mesh shape (default: $MESH_SHAPE)"
      echo "  --mesh-axes NAMES            Comma-separated axis names"
      echo ""
      echo "[Post] Post-processing"
      echo "  --post-workers N             Post-processing threads (default: $POST_WORKERS, 0 for synchronous)"
      echo "  --post-queue-size N          Unfinished tasks, including running tasks (default: $POST_QUEUE_SIZE)"
      echo ""
      echo "[Monitor]"
      echo "  --eval                      Show runtime timings and post-processing queue usage"
      echo ""
      echo "Debug"
      echo "  --no-prefetch               Disable hourly input prefetching"
      echo "  --no-async                  Run post-processing on the main thread"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "$SPECTRUM_DIR" || -z "$WAVE_NC" || -z "$WIND_NC" || -z "$START_DATE" || -z "$END_DATE" || -z "$CONFIG_FILE" || -z "$CHECKPOINT_DIR" || -z "$RESULTS_DIR" ]]; then
  echo "Error: missing required arguments"; echo "Use --help"; exit 1
fi

# export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CMD="\"$PYTHON_BIN\" inference_E2E_jax.py"
CMD="$CMD --spectrum-dir \"$SPECTRUM_DIR\""
CMD="$CMD --wave-nc \"$WAVE_NC\""
CMD="$CMD --wind-nc \"$WIND_NC\""
CMD="$CMD --start-date \"$START_DATE\""
CMD="$CMD --end-date \"$END_DATE\""
CMD="$CMD --config-file \"$CONFIG_FILE\""
CMD="$CMD --checkpoint-dir \"$CHECKPOINT_DIR\""
CMD="$CMD --results-dir \"$RESULTS_DIR\""
CMD="$CMD --iwp-save-interval $IWP_SAVE_INTERVAL"
CMD="$CMD --save-as $SAVE_AS"

if [[ -n "$CHECKPOINT_TIME" ]]; then CMD="$CMD --checkpoint-time \"$CHECKPOINT_TIME\""; fi
if [[ -n "$CHECKPOINT_INI_STATE" ]]; then CMD="$CMD --checkpoint-ini-state \"$CHECKPOINT_INI_STATE\""; fi
if [[ "$SAVE_IWP_LABEL" == true ]]; then CMD="$CMD --save-iwp-label"; fi
if [[ -n "$OUTPUT_PARAMS" ]]; then CMD="$CMD --output-params \"$OUTPUT_PARAMS\""; fi
if [[ -n "$INPUT_NORM_PATH" ]]; then CMD="$CMD --input-norm-path \"$INPUT_NORM_PATH\""; fi
if [[ -n "$PRE_CACHE_PATH" ]]; then CMD="$CMD --pre-cache-path \"$PRE_CACHE_PATH\""; fi
if [[ "$BUILD_PRE_CACHE" == true ]]; then CMD="$CMD --build-pre-cache"; fi
if [[ "$FORCE_REBUILD_PRE_CACHE" == true ]]; then CMD="$CMD --force-rebuild-pre-cache"; fi

# Pre
CMD="$CMD --pre-workers $PRE_WORKERS"
CMD="$CMD --pre-queue-size $PRE_QUEUE_SIZE"
CMD="$CMD --spectrum-read-workers $SPECTRUM_READ_WORKERS"
CMD="$CMD --era5-read-block-size $ERA5_READ_BLOCK_SIZE"
if [[ "$ERA5_PREFETCH" == true ]]; then CMD="$CMD --era5-prefetch"; fi

# Infer
CMD="$CMD --mesh-shape \"$MESH_SHAPE\""
if [[ -n "$MESH_AXES" ]]; then CMD="$CMD --mesh-axes \"$MESH_AXES\""; fi

# Post
CMD="$CMD --post-workers $POST_WORKERS"
CMD="$CMD --post-queue-size $POST_QUEUE_SIZE"

# Monitor and debug
if [[ "$EVAL" == true ]]; then CMD="$CMD --eval"; fi
for flag in "${debug_args[@]}"; do CMD="$CMD $flag"; done

echo "=========================================="
echo "JAX Distributed E2E Inference Config"
echo "=========================================="
echo "Spectrum Dir:         $SPECTRUM_DIR"
echo "Config File:          $CONFIG_FILE"
echo "Checkpoint Dir:       $CHECKPOINT_DIR"
echo "Results Dir:          $RESULTS_DIR"
echo "IWP Save Interval:    $IWP_SAVE_INTERVAL"
echo "Save As:              $SAVE_AS"
echo "Pre-cache Path:       ${PRE_CACHE_PATH:-<none>}"
echo "Build Pre-cache:      $BUILD_PRE_CACHE"
echo "Python Bin:           $PYTHON_BIN"
echo "------------------------------------------"
echo "[Pre] Input loading"
echo "  Workers:             $PRE_WORKERS"
echo "  Queue Size:          $PRE_QUEUE_SIZE"
echo "  Spectrum Workers:    $SPECTRUM_READ_WORKERS"
echo "  ERA5 Read Block Size: $ERA5_READ_BLOCK_SIZE"
echo "  ERA5 Window Prefetch: $ERA5_PREFETCH"
echo "[Infer] Device settings"
echo "  Mesh Shape:          $MESH_SHAPE"
echo "  Mesh Axes:           ${MESH_AXES:-<auto>}"
echo "[Post] Post-processing"
echo "  Workers:             $POST_WORKERS"
echo "  Queue Size:          $POST_QUEUE_SIZE"
echo "[Monitor]"
echo "  Eval:                $EVAL"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

eval "$CMD"
