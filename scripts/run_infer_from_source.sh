#!/bin/bash

# Neural Wave Inference From Source Script
# Usage: bash scripts/run_infer_from_source.sh [options]

# Defaults (adjust to your environment)
SPECTRUM_DIR="../WaveDataProcess/data/Global_clipped2/wave_spectrum_nc_2022"
WAVE_NC="../WaveDataProcess/data/ERA5_2023_wave_global.nc"
WIND_NC="../WaveDataProcess/data/ERA5_2023_wind_global.nc"
START_DATE='2023-01-01 00:00:00'
END_DATE='2023-12-31 23:00:00'

MODEL_PATH="../saved_models/case_c9_allRegions/best_model.pth"
CONFIG_FILE="./model_configs/model_unetParam_c5_sampling.gin"
RESULTS_DIR=""
POSTFIX="_0203_global"

BATCH_SIZE=1
LEAD_TIME=240
DEVICE="cuda:4"
COMPILE=true
SAVE_SAMPLE_NC=true
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_validate_norm_stats.json"
INPUT_NORM_PATH=""

SAMPLE_INDICES="0:8496:120"
VIZ_SAMPLES="0:355:75"
SAVE_SPECTRA_SAMPLES=""

# Parse CLI args
while [[ $# -gt 0 ]]; do
  case $1 in
    --spectrum-dir) SPECTRUM_DIR="$2"; shift 2 ;;
    --wave-nc) WAVE_NC="$2"; shift 2 ;;
    --wind-nc) WIND_NC="$2"; shift 2 ;;
    --start-date) START_DATE="$2"; shift 2 ;;
    --end-date) END_DATE="$2"; shift 2 ;;
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --config-file) CONFIG_FILE="$2"; shift 2 ;;
    --results-dir) RESULTS_DIR="$2"; shift 2 ;;
    --postfix) POSTFIX="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --lead-time) LEAD_TIME="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --sample-indices) SAMPLE_INDICES="$2"; shift 2 ;;
    --viz-samples) VIZ_SAMPLES="$2"; shift 2 ;;
    --save-spectra-samples) SAVE_SPECTRA_SAMPLES="$2"; shift 2 ;;
    --compile) COMPILE=true; shift ;;
    --save-sample-nc) SAVE_SAMPLE_NC=true; shift ;;
    --rescale-forcings) RESCALE_FORCINGS=true; shift ;;
    --norm-stats-path) NORM_STATS_PATH="$2"; shift 2 ;;
    --input-norm-path) INPUT_NORM_PATH="$2"; shift 2 ;;
    -h|--help)
      echo "Neural Wave Inference From Source"
      echo "Usage: $0 [options]"
      echo ""
      echo "Required options:"
      echo "  --spectrum-dir PATH       Directory of spectrum NetCDF files"
      echo "  --wave-nc PATH            Path to ERA5 wave NetCDF"
      echo "  --wind-nc PATH            Path to ERA5 wind NetCDF"
      echo "  --start-date DATETIME     Start datetime (e.g., '2022-01-03 00:00:00')"
      echo "  --end-date DATETIME       End datetime (e.g., '2022-01-07 23:00:00')"
      echo "  --config-file PATH        Gin config file"
      echo "  --results-dir PATH        Output directory"
      echo ""
      echo "Optional options:"
      echo "  --model-path PATH         Trained model .pth"
      echo "  --batch-size N            Default: 1"
      echo "  --lead-time N             Default: 240"
      echo "  --device DEVICE           cuda:0 | cpu"
      echo "  --postfix NAME            results dir postfix (default: default)"
      echo "  --sample-indices INDICES  'start:end:step' or 'i,j,k'"
      echo "  --viz-samples INDICES     indices for viz"
      echo "  --save-spectra-samples INDICES indices to save spectra"
      echo "  --compile                 enable torch.compile"
      echo "  --save-sample-nc          save integral params NetCDF"
      echo "  --rescale-forcings        no denorm for forcings"
      echo "  --norm-stats-path PATH    normalization stats JSON"
      echo "  --input-norm-path PATH    input normalization stats JSON (mean/std)"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

# Required checks
if [[ -z "$SPECTRUM_DIR" || -z "$WAVE_NC" || -z "$WIND_NC" || -z "$START_DATE" || -z "$END_DATE" || -z "$CONFIG_FILE" ]]; then
  echo "Error: missing required arguments"; echo "Use --help"; exit 1
fi

# Derive results dir if not provided
if [[ -z "$RESULTS_DIR" ]]; then
  CFG_BASE=$(basename "$CONFIG_FILE")
  MODEL_CFG_NAME="${CFG_BASE%.*}"
  RESULTS_DIR="infer_results/${MODEL_CFG_NAME}${POSTFIX}/inference_window"
fi

# Build command
CMD="python inference_from_source.py"
CMD="$CMD --spectrum-dir \"$SPECTRUM_DIR\""
CMD="$CMD --wave-nc \"$WAVE_NC\""
CMD="$CMD --wind-nc \"$WIND_NC\""
CMD="$CMD --start-date \"$START_DATE\""
CMD="$CMD --end-date \"$END_DATE\""
CMD="$CMD --config-file \"$CONFIG_FILE\""
CMD="$CMD --results-dir \"$RESULTS_DIR\""
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --lead-time $LEAD_TIME"
CMD="$CMD --device $DEVICE"

if [[ -n "$MODEL_PATH" ]]; then CMD="$CMD --model-path \"$MODEL_PATH\""; fi
if [[ -n "$SAMPLE_INDICES" ]]; then CMD="$CMD --sample-indices \"$SAMPLE_INDICES\""; fi
if [[ -n "$VIZ_SAMPLES" ]]; then CMD="$CMD --viz-samples \"$VIZ_SAMPLES\""; fi
if [[ -n "$SAVE_SPECTRA_SAMPLES" ]]; then CMD="$CMD --save-spectra-samples \"$SAVE_SPECTRA_SAMPLES\""; fi
if [[ "$COMPILE" == true ]]; then CMD="$CMD --compile"; fi
if [[ "$SAVE_SAMPLE_NC" == true ]]; then CMD="$CMD --save-sample-nc"; fi
if [[ "$RESCALE_FORCINGS" == true ]]; then CMD="$CMD --rescale-forcings"; fi
CMD="$CMD --norm-stats-path \"$NORM_STATS_PATH\""
if [[ -n "$INPUT_NORM_PATH" ]]; then CMD="$CMD --input-norm-path \"$INPUT_NORM_PATH\""; fi

# Print config
echo "=========================================="
echo "Inference From Source Configuration"
echo "=========================================="
echo "Spectrum Dir: $SPECTRUM_DIR"
echo "Wave NC: $WAVE_NC"
echo "Wind NC: $WIND_NC"
echo "Start: $START_DATE"
echo "End: $END_DATE"
echo "Model Path: $MODEL_PATH"
echo "Config File: $CONFIG_FILE"
echo "Results Dir: $RESULTS_DIR"
echo "Batch Size: $BATCH_SIZE"
echo "Lead Time: $LEAD_TIME"
echo "Device: $DEVICE"
echo "Sample Indices: $SAMPLE_INDICES"
echo "Viz Samples: $VIZ_SAMPLES"
echo "Save Spectra Samples: $SAVE_SPECTRA_SAMPLES"
echo "Compile: $COMPILE"
echo "Save Sample NC: $SAVE_SAMPLE_NC"
echo "Rescale Forcings: $RESCALE_FORCINGS"
echo "Norm Stats Path: $NORM_STATS_PATH"
echo "Input Norm Path: $INPUT_NORM_PATH"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

# Execute
eval $CMD
