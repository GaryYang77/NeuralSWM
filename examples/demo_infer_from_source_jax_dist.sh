#!/bin/bash
# Gate 6 — Demo distributed source inference.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="./examples/data/wave_spectrum_nc_2022_demo"
WAVE_NC="./examples/data/environ_forcings/ERA5_2022_wave_fujian_demo.nc"
WIND_NC="./examples/data/environ_forcings/ERA5_2022_wind_fujian_demo.nc"
LON_MIN=""
LON_MAX=""
LAT_MIN=""
LAT_MAX=""
ALTIMETRY_NC=""

START_DATE="2022-01-02 00:00:00"
END_DATE="2022-01-03 23:00:00"

CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend_sampling.gin"
CHECKPOINT_DIR="./examples/outputs/demo_train_jax/best_checkpoint"
RESULTS_DIR="./examples/outputs/demo_infer_from_source_jax_dist"

PYTHON_BIN="${PYTHON_BIN:-python}"
MESH_SHAPE="${MESH_SHAPE:-2}"
BATCH_SIZE=2
LEAD_TIME=3

while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint-dir) CHECKPOINT_DIR="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --mesh-shape) MESH_SHAPE="$2"; shift 2 ;;
    --lon) LON_MIN="$2"; LON_MAX="$3"; shift 3 ;;
    --lat) LAT_MIN="$2"; LAT_MAX="$3"; shift 3 ;;
    --altimetry-nc) ALTIMETRY_NC="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$RESULTS_DIR"

# export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "Running distributed source inference (mesh=$MESH_SHAPE)..."
CMD=(
  "$PYTHON_BIN" inference_jax_from_source.py
  --spectrum-dir "$SPECTRUM_DIR"
  --wave-nc "$WAVE_NC"
  --wind-nc "$WIND_NC"
  --start-date "$START_DATE"
  --end-date "$END_DATE"
  --config-file "$CONFIG_FILE"
  --checkpoint-dir "$CHECKPOINT_DIR"
  --results-dir "$RESULTS_DIR"
  --batch-size "$BATCH_SIZE"
  --lead-time "$LEAD_TIME"
  --sample-indices "0:8:1"
  --mesh-shape "$MESH_SHAPE"
)
if [[ -n "$LON_MIN" ]]; then CMD+=(--lon "$LON_MIN" "$LON_MAX"); fi
if [[ -n "$LAT_MIN" ]]; then CMD+=(--lat "$LAT_MIN" "$LAT_MAX"); fi
if [[ -n "$ALTIMETRY_NC" ]]; then CMD+=(--altimetry-nc "$ALTIMETRY_NC"); fi

"${CMD[@]}"

echo "Done. Results at: $RESULTS_DIR"
