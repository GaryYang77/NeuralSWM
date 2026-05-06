#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"

START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-03 23:00:00"

CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend_sampling.gin"
CHECKPOINT_DIR="./examples/outputs/demo_train_jax/best_checkpoint"
RESULTS_DIR="./examples/outputs/demo_infer_e2e_jax"

PYTHON_BIN="${PYTHON_BIN:-python}"
IWP_SAVE_INTERVAL=3
SAVE_AS="npz"

while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

echo "Running demo E2E JAX inference..."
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
  --output-params "swh,mwd,mwp"

echo "Done. Results at: $RESULTS_DIR"