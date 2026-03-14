#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"

START_DATE="2022-01-02 00:00:00"
END_DATE="2022-01-02 12:00:00"

CONFIG_FILE="./model_configs/model_mlp.gin"
MODEL_PATH="./examples/outputs/demo_train/best_model.pth"
RESULTS_DIR="./examples/outputs/demo_infer_e2e"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="cuda:0"
NUM_WORKERS=1
MAX_OUTSTANDING=2
IWP_SAVE_INTERVAL=3
SAVE_AS="npy"

while [[ $# -gt 0 ]]; do
  case $1 in
    --device) DEVICE="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

echo "Running demo E2E inference..."
"$PYTHON_BIN" inference_E2E.py \
  --spectrum-dir "$SPECTRUM_DIR" \
  --wave-nc "$WAVE_NC" \
  --wind-nc "$WIND_NC" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --config-file "$CONFIG_FILE" \
  --model-path "$MODEL_PATH" \
  --results-dir "$RESULTS_DIR" \
  --device "$DEVICE" \
  --num-workers "$NUM_WORKERS" \
  --max-outstanding "$MAX_OUTSTANDING" \
  --iwp-save-interval "$IWP_SAVE_INTERVAL" \
  --save-as "$SAVE_AS" \
  --output-params "swh,mwd,mwp"

echo "Done. Results at: $RESULTS_DIR"
