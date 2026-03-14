#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"

START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-02 23:00:00"

CONFIG_FILE="./model_configs/model_mlp.gin"
SAVE_DIR="./examples/outputs/demo_train"

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="cuda:0"
LEAD_TIME=3
BATCH_SIZE=1
EPOCHS=1
LR=5e-4
PATIENCE=2
TRAIN_SPLIT=0.8
NUM_WORKERS=0
SEED=42

while [[ $# -gt 0 ]]; do
  case $1 in
    --device) DEVICE="$2"; shift 2 ;;
    --save-dir) SAVE_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$SAVE_DIR"

echo "Running demo training..."
"$PYTHON_BIN" train_from_source.py \
  --spectrum-dir "$SPECTRUM_DIR" \
  --wave-nc "$WAVE_NC" \
  --wind-nc "$WIND_NC" \
  --start-date "$START_DATE" \
  --end-date "$END_DATE" \
  --config-file "$CONFIG_FILE" \
  --save-dir "$SAVE_DIR" \
  --device "$DEVICE" \
  --lead-time "$LEAD_TIME" \
  --batch-size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --learning-rate "$LR" \
  --patience "$PATIENCE" \
  --train-split-ratio "$TRAIN_SPLIT" \
  --num-workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --no-compile

echo "Done. Model should be at: $SAVE_DIR/best_model.pth"
