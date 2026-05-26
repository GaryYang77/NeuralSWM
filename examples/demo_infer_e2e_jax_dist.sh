#!/bin/bash
# Gate 6 — Demo distributed E2E streaming inference.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"

START_DATE="2022-01-02 00:00:00"
END_DATE="2022-01-02 12:00:00"

CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend_sampling.gin"
CHECKPOINT_DIR="./examples/outputs/demo_train_jax/best_checkpoint"
RESULTS_DIR="./examples/outputs/demo_infer_e2e_jax_dist"

PYTHON_BIN="${PYTHON_BIN:-python}"
MESH_SHAPE="${MESH_SHAPE:-2}"
IWP_SAVE_INTERVAL=3
SAVE_AS="npz"
NUM_WORKERS=1
PREFETCH_WORKERS=1
PREFETCH_QUEUE_SIZE=2
NO_PREFETCH=false
NO_ASYNC=false
USE_PRE_CACHE=true
PRE_CACHE_PATH=""
BUILD_PRE_CACHE=false
FORCE_REBUILD_PRE_CACHE=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --start-date) START_DATE="$2"; shift 2 ;;
    --end-date) END_DATE="$2"; shift 2 ;;
    --mesh-shape) MESH_SHAPE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --prefetch-workers) PREFETCH_WORKERS="$2"; shift 2 ;;
    --prefetch-queue-size) PREFETCH_QUEUE_SIZE="$2"; shift 2 ;;
    --pre-cache-path|--pre-cache) PRE_CACHE_PATH="$2"; shift 2 ;;
    --no-pre-cache) USE_PRE_CACHE=false; shift ;;
    --build-pre-cache) BUILD_PRE_CACHE=true; shift ;;
    --force-rebuild-pre-cache) FORCE_REBUILD_PRE_CACHE=true; shift ;;
    --no-prefetch) NO_PREFETCH=true; shift ;;
    --no-async) NO_ASYNC=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

# export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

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

PIPELINE_ARGS=()
if [[ "$NO_PREFETCH" == true ]]; then PIPELINE_ARGS+=(--no-prefetch); fi
if [[ "$NO_ASYNC" == true ]]; then PIPELINE_ARGS+=(--no-async); fi

echo "Running distributed E2E inference (mesh=$MESH_SHAPE)..."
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
  --mesh-shape "$MESH_SHAPE" \
  --num-workers "$NUM_WORKERS" \
  --prefetch-workers "$PREFETCH_WORKERS" \
  --prefetch-queue-size "$PREFETCH_QUEUE_SIZE" \
  "${CACHE_ARGS[@]}" \
  "${PIPELINE_ARGS[@]}"

echo "Done. Results at: $RESULTS_DIR"
