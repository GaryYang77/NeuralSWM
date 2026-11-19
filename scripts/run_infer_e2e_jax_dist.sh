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

# Distributed-specific defaults
MESH_SHAPE="${MESH_SHAPE:-1,1,1}"
MESH_AXES=""

# Threading pipeline
NUM_WORKERS=1               # post-processing thread pool workers (not source-loader workers)
MAX_OUTSTANDING=2           # max queued post-processing tasks (backpressure)
PREFETCH_WORKERS=2          # background data-loading workers
ERA5_READ_BLOCK_SIZE=24     # adjacent source time steps per ERA5 field read
ERA5_PREFETCH=false         # prepare the next ERA5 window in a background process
SPECTRUM_READ_WORKERS=12     # processes reading chunks within each NC spectrum; 0 uses serial reader
PREFETCH_QUEUE_SIZE=2       # max prefetched steps buffered before inference
NO_PREFETCH=false           # disable data prefetch thread
NO_ASYNC=false              # disable async post-processing
EVAL=false                  # enable runtime timing/congestion monitor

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
    --mesh-shape)           MESH_SHAPE="$2"; shift 2 ;;
    --mesh-axes)            MESH_AXES="$2"; shift 2 ;;
    --python-bin)           PYTHON_BIN="$2"; shift 2 ;;
    --num-workers)          NUM_WORKERS="$2"; shift 2 ;;
    --max-outstanding)      MAX_OUTSTANDING="$2"; shift 2 ;;
    --prefetch-workers)     PREFETCH_WORKERS="$2"; shift 2 ;;
    --era5-read-block-size) ERA5_READ_BLOCK_SIZE="$2"; shift 2 ;;
    --era5-prefetch)         ERA5_PREFETCH=true; shift ;;
    --spectrum-read-workers) SPECTRUM_READ_WORKERS="$2"; shift 2 ;;
    --prefetch-queue-size)  PREFETCH_QUEUE_SIZE="$2"; shift 2 ;;
    --no-prefetch)          NO_PREFETCH=true; shift ;;
    --no-async)             NO_ASYNC=true; shift ;;
    --eval)                 EVAL=true; shift ;;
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
      echo "  --mesh-shape SHAPE           Device mesh shape (default: 4)"
      echo "  --mesh-axes NAMES            Comma-separated axis names"
      echo ""
      echo "Threading pipeline options:"
      echo "  --num-workers N              Post-processing thread pool workers; 0 disables async (default: 4)"
      echo "  --max-outstanding N          Max queued post-processing tasks (default: 8)"
      echo "  --prefetch-workers N         Background data-loading workers (default: 1)"
      echo "  --era5-read-block-size N    Adjacent ERA5 steps per field read (default: 24, 1 for single-step reads)"
      echo "  --era5-prefetch              Prepare the next ERA5 window in a background process"
      echo "  --spectrum-read-workers N    Processes reading chunks within each NC spectrum (default: 0)"
      echo "  --prefetch-queue-size N      Max prefetched steps buffered before inference (default: 2)"
      echo "  --no-prefetch                Disable the hourly step prefetch thread"
      echo "  --no-async                   Disable async post-processing (serial fallback)"
      echo "  --eval                       Enable runtime timing/congestion monitor"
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
CMD="$CMD --mesh-shape \"$MESH_SHAPE\""

if [[ -n "$CHECKPOINT_TIME" ]]; then CMD="$CMD --checkpoint-time \"$CHECKPOINT_TIME\""; fi
if [[ -n "$CHECKPOINT_INI_STATE" ]]; then CMD="$CMD --checkpoint-ini-state \"$CHECKPOINT_INI_STATE\""; fi
if [[ "$SAVE_IWP_LABEL" == true ]]; then CMD="$CMD --save-iwp-label"; fi
if [[ -n "$OUTPUT_PARAMS" ]]; then CMD="$CMD --output-params \"$OUTPUT_PARAMS\""; fi
if [[ -n "$INPUT_NORM_PATH" ]]; then CMD="$CMD --input-norm-path \"$INPUT_NORM_PATH\""; fi
if [[ -n "$PRE_CACHE_PATH" ]]; then CMD="$CMD --pre-cache-path \"$PRE_CACHE_PATH\""; fi
if [[ "$BUILD_PRE_CACHE" == true ]]; then CMD="$CMD --build-pre-cache"; fi
if [[ "$FORCE_REBUILD_PRE_CACHE" == true ]]; then CMD="$CMD --force-rebuild-pre-cache"; fi
if [[ -n "$MESH_AXES" ]]; then CMD="$CMD --mesh-axes \"$MESH_AXES\""; fi

# Threading pipeline
CMD="$CMD --num-workers $NUM_WORKERS"
CMD="$CMD --max-outstanding $MAX_OUTSTANDING"
CMD="$CMD --prefetch-workers $PREFETCH_WORKERS"
CMD="$CMD --era5-read-block-size $ERA5_READ_BLOCK_SIZE"
if [[ "$ERA5_PREFETCH" == true ]]; then CMD="$CMD --era5-prefetch"; fi
CMD="$CMD --spectrum-read-workers $SPECTRUM_READ_WORKERS"
CMD="$CMD --prefetch-queue-size $PREFETCH_QUEUE_SIZE"
if [[ "$NO_PREFETCH" == true ]]; then CMD="$CMD --no-prefetch"; fi
if [[ "$NO_ASYNC" == true ]]; then CMD="$CMD --no-async"; fi
if [[ "$EVAL" == true ]]; then CMD="$CMD --eval"; fi

echo "=========================================="
echo "JAX Distributed E2E Inference Config"
echo "=========================================="
echo "Spectrum Dir:         $SPECTRUM_DIR"
echo "Config File:          $CONFIG_FILE"
echo "Checkpoint Dir:       $CHECKPOINT_DIR"
echo "Results Dir:          $RESULTS_DIR"
echo "Mesh Shape:           $MESH_SHAPE"
echo "Mesh Axes:            ${MESH_AXES:-<auto>}"
echo "IWP Save Interval:    $IWP_SAVE_INTERVAL"
echo "Save As:              $SAVE_AS"
echo "Pre-cache Path:       ${PRE_CACHE_PATH:-<none>}"
echo "Build Pre-cache:      $BUILD_PRE_CACHE"
echo "Python Bin:           $PYTHON_BIN"
echo "------------------------------------------"
echo "Num Workers:          $NUM_WORKERS"
echo "Max Outstanding:      $MAX_OUTSTANDING"
echo "Prefetch Workers:     $PREFETCH_WORKERS"
echo "ERA5 Read Block Size: $ERA5_READ_BLOCK_SIZE"
echo "ERA5 Window Prefetch: $ERA5_PREFETCH"
echo "Spectrum Read Workers: $SPECTRUM_READ_WORKERS"
echo "Prefetch Queue Size:  $PREFETCH_QUEUE_SIZE"
echo "No Prefetch:          $NO_PREFETCH"
echo "No Async:             $NO_ASYNC"
echo "Eval Monitor:         $EVAL"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

eval "$CMD"
