#!/bin/bash

# Neural Wave JAX Distributed Inference From Source Script
# Usage: bash scripts/run_infer_from_source_jax_dist.sh [options]
#
# This script calls inference_jax_from_source.py with --mesh-shape to enable
# SPMD distributed inference across multiple devices.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
cd "$REPO_DIR"

SPECTRUM_DIR="../WaveDataProcess/data/Global_clipped2/wave_spectrum_nc_2022"
WAVE_NC="../WaveDataProcess/data/ERA5_2023_wave_global.nc"
WIND_NC="../WaveDataProcess/data/ERA5_2023_wind_global.nc"
LON_MIN=""
LON_MAX=""
LAT_MIN=""
LAT_MAX=""
ALTIMETRY_NC=""
START_DATE='2023-01-01 00:00:00'
END_DATE='2023-12-31 23:00:00'

CHECKPOINT_DIR="../saved_models_jax/case_c9_allRegions/best_checkpoint"
CONFIG_FILE="./configs/model_mlpParam_c5_sdnEmb2_NNTend.gin"
RESULTS_DIR=""
POSTFIX="_dist"

BATCH_SIZE=1
LEAD_TIME=240
NUM_WORKERS=0
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_validate_norm_stats.json"
INPUT_NORM_PATH=""
OUTPUT_PARAMS="swh,mwd,mwp"

SAMPLE_INDICES="0:8496:120"
SAVE_SPECTRA_SAMPLES=""
SAVE_SAMPLE_NC=true
PYTHON_BIN="${PYTHON_BIN:-python}"

# Distributed-specific defaults
MESH_SHAPE="${MESH_SHAPE:-1,2,2}"
MESH_AXES=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --spectrum-dir)         SPECTRUM_DIR="$2"; shift 2 ;;
    --wave-nc)              WAVE_NC="$2"; shift 2 ;;
    --wind-nc)              WIND_NC="$2"; shift 2 ;;
    --lon)                  LON_MIN="$2"; LON_MAX="$3"; shift 3 ;;
    --lat)                  LAT_MIN="$2"; LAT_MAX="$3"; shift 3 ;;
    --altimetry-nc)         ALTIMETRY_NC="$2"; shift 2 ;;
    --start-date)           START_DATE="$2"; shift 2 ;;
    --end-date)             END_DATE="$2"; shift 2 ;;
    --checkpoint-dir)       CHECKPOINT_DIR="$2"; shift 2 ;;
    --config-file)          CONFIG_FILE="$2"; shift 2 ;;
    --results-dir)          RESULTS_DIR="$2"; shift 2 ;;
    --postfix)              POSTFIX="$2"; shift 2 ;;
    --batch-size)           BATCH_SIZE="$2"; shift 2 ;;
    --lead-time)            LEAD_TIME="$2"; shift 2 ;;
    --num-workers)          NUM_WORKERS="$2"; shift 2 ;;
    --sample-indices)       SAMPLE_INDICES="$2"; shift 2 ;;
    --save-spectra-samples) SAVE_SPECTRA_SAMPLES="$2"; shift 2 ;;
    --save-sample-nc)       SAVE_SAMPLE_NC=true; shift ;;
    --rescale-forcings)     RESCALE_FORCINGS=true; shift ;;
    --norm-stats-path)      NORM_STATS_PATH="$2"; shift 2 ;;
    --input-norm-path)      INPUT_NORM_PATH="$2"; shift 2 ;;
    --output-params)        OUTPUT_PARAMS="$2"; shift 2 ;;
    --mesh-shape)           MESH_SHAPE="$2"; shift 2 ;;
    --mesh-axes)            MESH_AXES="$2"; shift 2 ;;
    --python-bin)           PYTHON_BIN="$2"; shift 2 ;;
    -h|--help)
      echo "Neural Wave JAX Distributed Inference From Source"
      echo "Usage: $0 [options]"
      echo ""
      echo "Options:"
      echo "  --spectrum-dir PATH       Directory of spectrum NetCDF files"
      echo "  --wave-nc PATH            Path to ERA5 wave NetCDF"
      echo "  --wind-nc PATH            Path to ERA5 wind NetCDF"
      echo "  --lon MIN MAX             Optional continuous longitude bounds"
      echo "  --lat A B                 Optional latitude bounds (either order)"
      echo "  --altimetry-nc PATH       Optional single altimetry NetCDF for evaluation"
      echo "  --start-date DATETIME     Start datetime"
      echo "  --end-date DATETIME       End datetime"
      echo "  --config-file PATH        JAX gin config file"
      echo "  --checkpoint-dir PATH     JAX checkpoint directory"
      echo "  --results-dir PATH        Output directory"
      echo "  --batch-size N            Default: 1"
      echo "  --lead-time N             Default: 240"
      echo "  --num-workers N           Default: 0"
      echo "  --sample-indices INDICES  'start:end:step' or 'i,j,k'"
      echo "  --rescale-forcings        Enable forcing rescaling"
      echo "  --norm-stats-path PATH    Normalization stats JSON"
      echo "  --input-norm-path PATH    Input normalization stats JSON"
      echo "  --output-params PARAMS    e.g. 'swh,mwd,mwp,stokes'"
      echo "  --mesh-shape SHAPE        Device mesh shape (default: 4)"
      echo "  --mesh-axes NAMES         Comma-separated axis names"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "$SPECTRUM_DIR" || -z "$WAVE_NC" || -z "$WIND_NC" || -z "$START_DATE" || -z "$END_DATE" || -z "$CONFIG_FILE" || -z "$CHECKPOINT_DIR" ]]; then
  echo "Error: missing required arguments"; echo "Use --help"; exit 1
fi

if [[ -z "$RESULTS_DIR" ]]; then
  CONFIG_STEM="$(basename "$CONFIG_FILE" .gin)"
  RESULTS_DIR="infer_results_jax/${CONFIG_STEM}${POSTFIX}/inference_window"
fi

# export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

CMD="\"$PYTHON_BIN\" inference_jax_from_source.py"
CMD="$CMD --spectrum-dir \"$SPECTRUM_DIR\""
CMD="$CMD --wave-nc \"$WAVE_NC\""
CMD="$CMD --wind-nc \"$WIND_NC\""
CMD="$CMD --start-date \"$START_DATE\""
CMD="$CMD --end-date \"$END_DATE\""
CMD="$CMD --config-file \"$CONFIG_FILE\""
CMD="$CMD --checkpoint-dir \"$CHECKPOINT_DIR\""
CMD="$CMD --results-dir \"$RESULTS_DIR\""
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --lead-time $LEAD_TIME"
CMD="$CMD --num-workers $NUM_WORKERS"
CMD="$CMD --output-params \"$OUTPUT_PARAMS\""
CMD="$CMD --mesh-shape \"$MESH_SHAPE\""

if [[ -n "$LON_MIN" ]]; then CMD="$CMD --lon $LON_MIN $LON_MAX"; fi
if [[ -n "$LAT_MIN" ]]; then CMD="$CMD --lat $LAT_MIN $LAT_MAX"; fi
if [[ -n "$ALTIMETRY_NC" ]]; then CMD="$CMD --altimetry-nc \"$ALTIMETRY_NC\""; fi
if [[ -n "$SAMPLE_INDICES" ]]; then CMD="$CMD --sample-indices \"$SAMPLE_INDICES\""; fi
if [[ -n "$SAVE_SPECTRA_SAMPLES" ]]; then CMD="$CMD --save-spectra-samples \"$SAVE_SPECTRA_SAMPLES\""; fi
if [[ "$SAVE_SAMPLE_NC" == true ]]; then CMD="$CMD --save-sample-nc"; fi
if [[ "$RESCALE_FORCINGS" == true ]]; then CMD="$CMD --rescale-forcings"; fi
if [[ -n "$NORM_STATS_PATH" ]]; then CMD="$CMD --norm-stats-path \"$NORM_STATS_PATH\""; fi
if [[ -n "$INPUT_NORM_PATH" ]]; then CMD="$CMD --input-norm-path \"$INPUT_NORM_PATH\""; fi
if [[ -n "$MESH_AXES" ]]; then CMD="$CMD --mesh-axes \"$MESH_AXES\""; fi

echo "=========================================="
echo "JAX Distributed Inference From Source"
echo "=========================================="
echo "Spectrum Dir:    $SPECTRUM_DIR"
echo "Config File:     $CONFIG_FILE"
echo "Checkpoint Dir:  $CHECKPOINT_DIR"
echo "Results Dir:     $RESULTS_DIR"
echo "Lon Bounds:      ${LON_MIN:+$LON_MIN $LON_MAX}"
echo "Lat Bounds:      ${LAT_MIN:+$LAT_MIN $LAT_MAX}"
echo "Altimetry NC:    ${ALTIMETRY_NC:-<none>}"
echo "Mesh Shape:      $MESH_SHAPE"
echo "Mesh Axes:       ${MESH_AXES:-<auto>}"
echo "Batch Size:      $BATCH_SIZE"
echo "Lead Time:       $LEAD_TIME"
echo "Python Bin:      $PYTHON_BIN"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

eval "$CMD"
