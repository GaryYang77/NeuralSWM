 #!/bin/bash
# Gate 6 — Demo distributed training from source data.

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
SWH_WEIGHT=0.0

START_DATE="2022-01-01 00:00:00"
END_DATE="2022-01-02 23:00:00"

CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend_sampling.gin"
SAVE_DIR="./examples/outputs/demo_train_jax_dist"

PYTHON_BIN="${PYTHON_BIN:-python}"
# Phase 1 default: per-phase rematerialization is the recommended global
# training setting because it materially lowers activation memory.
CHECKPOINT_LEVEL="${CHECKPOINT_LEVEL:-per_phase}"
MESH_SHAPE="${MESH_SHAPE:-2}"
LEAD_TIME=3
LEAD_TIME_LOSS_INTERVAL=1
BATCH_SIZE=2
EPOCHS=1
LR=5e-4
PATIENCE=2
TRAIN_SPLIT=0.8
NUM_WORKERS=0
DEVICE_PREFETCH_BUFFER=2
SEED=42
CACHE_ROOT=""
NO_SOURCE_CACHE=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --save-dir) SAVE_DIR="$2"; shift 2 ;;
    --checkpoint-level) CHECKPOINT_LEVEL="$2"; shift 2 ;;
    --mesh-shape) MESH_SHAPE="$2"; shift 2 ;;
    --lead-time-loss-interval) LEAD_TIME_LOSS_INTERVAL="$2"; shift 2 ;;
    --lon) LON_MIN="$2"; LON_MAX="$3"; shift 3 ;;
    --lat) LAT_MIN="$2"; LAT_MAX="$3"; shift 3 ;;
    --altimetry-nc) ALTIMETRY_NC="$2"; shift 2 ;;
    --swh-weight) SWH_WEIGHT="$2"; shift 2 ;;
    --cache-root) CACHE_ROOT="$2"; shift 2 ;;
    --device-prefetch-buffer) DEVICE_PREFETCH_BUFFER="$2"; shift 2 ;;
    --no-source-cache) NO_SOURCE_CACHE=true; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

mkdir -p "$SAVE_DIR"

# export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "Running distributed JAX demo training (mesh=$MESH_SHAPE)..."
echo "Checkpoint level: $CHECKPOINT_LEVEL"
echo "Lead-time loss interval: $LEAD_TIME_LOSS_INTERVAL"
echo "Lon bounds: ${LON_MIN:+$LON_MIN $LON_MAX}"
echo "Lat bounds: ${LAT_MIN:+$LAT_MIN $LAT_MAX}"
echo "Altimetry NC: ${ALTIMETRY_NC:-<none>}"
echo "SWH weight: $SWH_WEIGHT"
echo "Device prefetch buffer: $DEVICE_PREFETCH_BUFFER"
echo "Source cache: $([[ "$NO_SOURCE_CACHE" == true ]] && echo disabled || echo enabled)"

CMD=(
  "$PYTHON_BIN" train_jax.py
  --data-mode source
  --spectrum-dir "$SPECTRUM_DIR"
  --wave-nc "$WAVE_NC"
  --wind-nc "$WIND_NC"
  --start-date "$START_DATE"
  --end-date "$END_DATE"
  --config-file "$CONFIG_FILE"
  --save-dir "$SAVE_DIR"
  --lead-time "$LEAD_TIME"
  --lead-time-loss-interval "$LEAD_TIME_LOSS_INTERVAL"
  --batch-size "$BATCH_SIZE"
  --epochs "$EPOCHS"
  --learning-rate "$LR"
  --patience "$PATIENCE"
  --train-split-ratio "$TRAIN_SPLIT"
  --num-workers "$NUM_WORKERS"
  --device-prefetch-buffer "$DEVICE_PREFETCH_BUFFER"
  --seed "$SEED"
  --checkpoint-level "$CHECKPOINT_LEVEL"
  --mesh-shape "$MESH_SHAPE"
)

if [[ -n "$LON_MIN" ]]; then
  CMD+=(--lon "$LON_MIN" "$LON_MAX")
fi
if [[ -n "$LAT_MIN" ]]; then
  CMD+=(--lat "$LAT_MIN" "$LAT_MAX")
fi
if [[ -n "$ALTIMETRY_NC" ]]; then
  CMD+=(--altimetry-nc "$ALTIMETRY_NC")
fi
CMD+=(--swh-weight "$SWH_WEIGHT")

if [[ -n "$CACHE_ROOT" ]]; then
  CMD+=(--cache-root "$CACHE_ROOT")
fi
if [[ "$NO_SOURCE_CACHE" == true ]]; then
  CMD+=(--no-source-cache)
fi

"${CMD[@]}"

echo "Done. Checkpoints at: $SAVE_DIR"
