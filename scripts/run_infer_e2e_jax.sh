#!/bin/bash

# NeuralWave JAX End-to-End (E2E) Streaming Inference Script
# Usage: bash scripts/run_infer_e2e_jax.sh [options]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="../WaveDataProcess/data/Global_clipped2/wave_spectrum_nc_2023"
WAVE_NC="../WaveDataProcess/data/ERA5_2023_wave_global.nc"
WIND_NC="../WaveDataProcess/data/ERA5_2023_wind_global.nc"
START_DATE='2023-01-01 00:00:00'
END_DATE='2023-01-31 23:00:00'

CHECKPOINT_DIR="../saved_models_jax/case_c9_allRegions/best_checkpoint"
CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend.gin"
RESULTS_DIR="../infer_results_jax/model_mlpParam_c5_e2e_global_periodic"

CHECKPOINT_TIME="2023-01-31 00:00:00"
CHECKPOINT_INI_STATE=""
IWP_SAVE_INTERVAL=1
SAVE_IWP_LABEL=true
OUTPUT_PARAMS=""
SAVE_AS="npy"
INPUT_NORM_PATH=""
PYTHON_BIN="${PYTHON_BIN:-python}"

# Pre · Input loading
PRE_WORKERS=1              # workers preparing complete hourly inputs
PRE_QUEUE_SIZE=2           # ready hourly inputs waiting for inference
ERA5_READ_BLOCK_SIZE=24     # adjacent time steps per ERA5 field read
ERA5_PREFETCH=false        # prepare the next ERA5 window in a background process

# Post · Post-processing
POST_WORKERS=4             # post-processing threads (0 runs on the main thread)
POST_QUEUE_SIZE=8          # unfinished post-processing tasks, including running tasks

# Monitor
EVAL=false                 # show runtime timing and post-processing queue usage

debug_args=()

while [[ $# -gt 0 ]]; do
  case $1 in
    --spectrum-dir) SPECTRUM_DIR="$2"; shift 2 ;;
    --wave-nc) WAVE_NC="$2"; shift 2 ;;
    --wind-nc) WIND_NC="$2"; shift 2 ;;
    --start-date) START_DATE="$2"; shift 2 ;;
    --end-date) END_DATE="$2"; shift 2 ;;
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --config-file) CONFIG_FILE="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --checkpoint-time) CHECKPOINT_TIME="$2"; shift 2 ;;
    --checkpoint-ini-state) CHECKPOINT_INI_STATE="$2"; shift 2 ;;
    --iwp-save-interval) IWP_SAVE_INTERVAL="$2"; shift 2 ;;
    --save-iwp-label) SAVE_IWP_LABEL=true; shift ;;
    --output-params) OUTPUT_PARAMS="$2"; shift 2 ;;
    --save-as) SAVE_AS="$2"; shift 2 ;;
    --input-norm-path) INPUT_NORM_PATH="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    --pre-workers)          PRE_WORKERS="$2"; shift 2 ;;
    --pre-queue-size)       PRE_QUEUE_SIZE="$2"; shift 2 ;;
    --era5-read-block-size) ERA5_READ_BLOCK_SIZE="$2"; shift 2 ;;
    --era5-prefetch)        ERA5_PREFETCH=true; shift ;;
    --post-workers)         POST_WORKERS="$2"; shift 2 ;;
    --post-queue-size)      POST_QUEUE_SIZE="$2"; shift 2 ;;
    --eval)                 EVAL=true; shift ;;
    --no-prefetch|--no-async) debug_args+=("$1"); shift ;;
    -h|--help)
      echo "NeuralWave JAX E2E Streaming Inference"
      echo "Usage: $0 [options]"
      echo ""
      echo "Required options:"
      echo "  --spectrum-dir PATH          Directory of spectrum files"
      echo "  --wave-nc PATH               Path to ERA5 wave NetCDF"
      echo "  --wind-nc PATH               Path to ERA5 wind NetCDF"
      echo "  --start-date DATETIME        Start datetime"
      echo "  --end-date DATETIME          End datetime"
      echo "  --config-file PATH           JAX gin config file"
      echo "  --checkpoint-dir PATH        JAX checkpoint directory"
      echo "  --results-dir PATH           Output directory"
      echo ""
      echo "Optional options:"
      echo "  --checkpoint-time LIST       Comma-separated checkpoint timestamps"
      echo "  --checkpoint-ini-state PATH  Resume spectrum checkpoint"
      echo "  --iwp-save-interval N        Save IWP every N steps"
      echo "  --save-iwp-label             Also save label IWP"
      echo "  --output-params PARAMS       e.g. 'swh,mwd,mwp,stokes'"
      echo "  --save-as FORMAT             'nc' or 'npz'"
      echo "  --input-norm-path PATH       Input normalization stats JSON"
      echo ""
      echo "[Pre] Input loading"
      echo "  --pre-workers N              Workers preparing hourly inputs (default: $PRE_WORKERS)"
      echo "  --pre-queue-size N           Ready inputs waiting for inference (default: $PRE_QUEUE_SIZE)"
      echo "  --era5-read-block-size N     Adjacent time steps per ERA5 field read (default: $ERA5_READ_BLOCK_SIZE)"
      echo "  --era5-prefetch              Prepare the next ERA5 window in a background process"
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

if [[ "$SAVE_AS" == "npy" ]]; then
  SAVE_AS="npz"
fi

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

# Pre
CMD="$CMD --pre-workers $PRE_WORKERS"
CMD="$CMD --pre-queue-size $PRE_QUEUE_SIZE"
CMD="$CMD --era5-read-block-size $ERA5_READ_BLOCK_SIZE"
if [[ "$ERA5_PREFETCH" == true ]]; then CMD="$CMD --era5-prefetch"; fi

# Post
CMD="$CMD --post-workers $POST_WORKERS"
CMD="$CMD --post-queue-size $POST_QUEUE_SIZE"

# Monitor and debug
if [[ "$EVAL" == true ]]; then CMD="$CMD --eval"; fi
for flag in "${debug_args[@]}"; do CMD="$CMD $flag"; done

echo "=========================================="
echo "JAX E2E Streaming Inference Configuration"
echo "=========================================="
echo "Spectrum Dir:         $SPECTRUM_DIR"
echo "Wave NC:              $WAVE_NC"
echo "Wind NC:              $WIND_NC"
echo "Start Date:           $START_DATE"
echo "End Date:             $END_DATE"
echo "Checkpoint Dir:       $CHECKPOINT_DIR"
echo "Config File:          $CONFIG_FILE"
echo "Results Dir:          $RESULTS_DIR"
echo "Checkpoint Time:      ${CHECKPOINT_TIME:-<none>}"
echo "Checkpoint Ini State: ${CHECKPOINT_INI_STATE:-<none>}"
echo "IWP Save Interval:    $IWP_SAVE_INTERVAL"
echo "Save IWP Label:       $SAVE_IWP_LABEL"
echo "Output Params:        ${OUTPUT_PARAMS:-<default>}"
echo "Input Norm Path:      ${INPUT_NORM_PATH:-<none>}"
echo "Save As:              $SAVE_AS"
echo "Python Bin:           $PYTHON_BIN"
echo "------------------------------------------"
echo "[Pre] Input loading"
echo "  Workers:             $PRE_WORKERS"
echo "  Queue Size:          $PRE_QUEUE_SIZE"
echo "  ERA5 Read Block Size: $ERA5_READ_BLOCK_SIZE"
echo "  ERA5 Window Prefetch: $ERA5_PREFETCH"
echo "[Post] Post-processing"
echo "  Workers:             $POST_WORKERS"
echo "  Queue Size:          $POST_QUEUE_SIZE"
echo "[Monitor]"
echo "  Eval:                $EVAL"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

eval "$CMD"
