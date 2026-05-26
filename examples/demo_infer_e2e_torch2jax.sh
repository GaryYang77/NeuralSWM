#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"

START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-03 00:00:00"

CONFIG_FILE="./configs/model_unetParam_c5.gin"
CHECKPOINT_DIR="${NEURALWAVE_TORCH_CKPT:-E:/NeuralWave manuscript/Physics-Embeded Neural Spectral Wave Model/Physics-embedded-Neural-Spectral-Wave-Model/saved_models/Joint-Trained/best_model.pth}"
RESULTS_DIR="./examples/outputs/demo_infer_e2e_torch2jax"

PYTHON_BIN="${PYTHON_BIN:-python}"
IWP_SAVE_INTERVAL=3
SAVE_AS="npz"
USE_PRE_CACHE=true
PRE_CACHE_PATH=""
BUILD_PRE_CACHE=false
FORCE_REBUILD_PRE_CACHE=false
PREFETCH_WORKERS=1
PREFETCH_QUEUE_SIZE=2

while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --start-date) START_DATE="$2"; shift 2 ;;
    --end-date) END_DATE="$2"; shift 2 ;;
    --iwp-save-interval) IWP_SAVE_INTERVAL="$2"; shift 2 ;;
    --save-as) SAVE_AS="$2"; shift 2 ;;
    --pre-cache-path|--pre-cache) PRE_CACHE_PATH="$2"; shift 2 ;;
    --no-pre-cache) USE_PRE_CACHE=false; shift ;;
    --build-pre-cache) BUILD_PRE_CACHE=true; shift ;;
    --force-rebuild-pre-cache) FORCE_REBUILD_PRE_CACHE=true; shift ;;
    --prefetch-workers) PREFETCH_WORKERS="$2"; shift 2 ;;
    --prefetch-queue-size) PREFETCH_QUEUE_SIZE="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

if [[ "$USE_PRE_CACHE" == true && -z "$PRE_CACHE_PATH" ]]; then
  PRE_CACHE_PATH="$(SPECTRUM_DIR="$SPECTRUM_DIR" WAVE_NC="$WAVE_NC" WIND_NC="$WIND_NC" START_DATE="$START_DATE" END_DATE="$END_DATE" "$PYTHON_BIN" -c "import os; from dataset_source_jax import resolve_e2e_pre_cache_dir; print(resolve_e2e_pre_cache_dir(spectrum_dir=os.environ['SPECTRUM_DIR'], wave_nc=os.environ['WAVE_NC'], wind_nc=os.environ['WIND_NC'], start_date=os.environ['START_DATE'], end_date=os.environ['END_DATE'], pre_cache_root='./examples/cache/e2e_precache'))")"
fi

CACHE_ARGS=()
if [[ "$USE_PRE_CACHE" == true ]]; then
  CACHE_ARGS+=(--pre-cache-path "$PRE_CACHE_PATH")
  if [[ "$BUILD_PRE_CACHE" == true || ! -f "$PRE_CACHE_PATH/manifest.json" ]]; then
    CACHE_ARGS+=(--build-pre-cache)
  fi
  if [[ "$FORCE_REBUILD_PRE_CACHE" == true ]]; then
    CACHE_ARGS+=(--force-rebuild-pre-cache)
  fi
fi

echo "Running demo E2E JAX inference from Torch checkpoint..."
if [[ "$USE_PRE_CACHE" == true ]]; then
  echo "E2E pre-cache: $PRE_CACHE_PATH"
fi
"$PYTHON_BIN" inference_E2E_jax.py \
  --spectrum-dir "$SPECTRUM_DIR" \
  --wave-nc "$WAVE_NC" \
  --wind-nc "$WIND_NC" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --config-file "$CONFIG_FILE" \
  --checkpoint-dir "$CHECKPOINT_DIR" \
  --results-dir "$RESULTS_DIR" \
  --iwp-save-interval "$IWP_SAVE_INTERVAL" \
  --save-as "$SAVE_AS" \
  --output-params "swh,mwd,mwp" \
  --prefetch-workers "$PREFETCH_WORKERS" \
  --prefetch-queue-size "$PREFETCH_QUEUE_SIZE" \
  "${CACHE_ARGS[@]}"

echo "Done. Results at: $RESULTS_DIR"
