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
NO_PREFETCH=false
NO_ASYNC=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --mesh-shape) MESH_SHAPE="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --no-prefetch) NO_PREFETCH=true; shift ;;
    --no-async) NO_ASYNC=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

# export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "Running distributed E2E inference (mesh=$MESH_SHAPE)..."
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
  $( [[ "$NO_PREFETCH" == true ]] && printf '%s' '--no-prefetch' ) \
  $( [[ "$NO_ASYNC" == true ]] && printf '%s' '--no-async' )

echo "Done. Results at: $RESULTS_DIR"
