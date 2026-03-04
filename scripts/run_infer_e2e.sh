#!/bin/bash

# ============================================================================
# NeuralWave End-to-End (E2E) Streaming Inference Script — Threaded Pipeline
#
# 逐时间步流式推理：以 START_DATE（或 checkpoint）为起点逐小时自回归推进到
# END_DATE，每步仅保留 spec_next，按 CHECKPOINT_TIME 保存谱快照，按
# IWP_SAVE_INTERVAL 保存积分参数。
#
# 多线程优化：
#   1. Prefetch Thread   – 后台预取下一步 NC 数据
#   2. PostProc Pool     – 异步 RMSE/IWP 计算 + 文件保存
#   3. Backpressure      – Semaphore 背压控制内存
#
# Usage: bash scripts/run_infer_e2e_thread.sh [options]
# ============================================================================

# ---- Defaults (adjust to your environment) ----
SPECTRUM_DIR="../WaveDataProcess/data/Global_clipped2/wave_spectrum_nc_2023"
# SPECTRUM_DIR="../WaveDataProcess/data/SouthChinaSea/wave_spectrum_nc_2023"
WAVE_NC="../WaveDataProcess/data/ERA5_2023_wave_global.nc"
WIND_NC="../WaveDataProcess/data/ERA5_2023_wind_global.nc"
START_DATE='2023-01-01 00:00:00'
END_DATE='2023-01-31 23:00:00'

MODEL_PATH="../saved_models/case_c9_allRegions/best_model.pth"
CONFIG_FILE="./model_configs/model_unetParam_c5_sampling.gin"
RESULTS_DIR="../infer_results/model_unetParam_c5_e2e_global_periodic"
#POSTFIX="_e2e_global"

DEVICE="cuda:4"
COMPILE=true
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_validate_norm_stats.json"
INPUT_NORM_PATH=""

# E2E specific
CHECKPOINT_TIME="2023-01-31 00:00:00"          # comma-separated, e.g. "2023-01-31 00:00:00,2023-02-28 00:00:00"
#CHECKPOINT_INI_STATE="../infer_results/model_unetParam_c5_e2e/e2e_inference/checkpoint_spectra/DWS_20230131_00.nc"     # path to DWS_yyyymmdd_hh.nc to resume
IWP_SAVE_INTERVAL=1        # save IWP every N steps (1 = every hour)
SAVE_IWP_LABEL=true        # also save label IWP
OUTPUT_PARAMS=""            # e.g. "swh,mwd,mwp,stokes"

# Threading pipeline
NUM_WORKERS=4               # post-processing thread pool workers
MAX_OUTSTANDING=8           # max queued post-processing tasks (backpressure)
NO_PREFETCH=false           # disable data prefetch thread
NO_ASYNC=false              # disable async post-processing
EVAL=false                  # enable runtime timing/congestion monitor
SAVE_AS="npy"               # IWP save format: 'nc' or 'npy' (npy = lock-free, faster)

# ---- Parse CLI args ----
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
    --device) DEVICE="$2"; shift 2 ;;
    --compile) COMPILE=true; shift ;;
    --rescale-forcings) RESCALE_FORCINGS=true; shift ;;
    --norm-stats-path) NORM_STATS_PATH="$2"; shift 2 ;;
    --input-norm-path) INPUT_NORM_PATH="$2"; shift 2 ;;
    --checkpoint-time) CHECKPOINT_TIME="$2"; shift 2 ;;
    --checkpoint-ini-state) CHECKPOINT_INI_STATE="$2"; shift 2 ;;
    --iwp-save-interval) IWP_SAVE_INTERVAL="$2"; shift 2 ;;
    --save-iwp-label) SAVE_IWP_LABEL=true; shift ;;
    --output-params) OUTPUT_PARAMS="$2"; shift 2 ;;
    --num-workers) NUM_WORKERS="$2"; shift 2 ;;
    --max-outstanding) MAX_OUTSTANDING="$2"; shift 2 ;;
    --no-prefetch) NO_PREFETCH=true; shift ;;
    --no-async) NO_ASYNC=true; shift ;;
    --eval) EVAL=true; shift ;;
    --save-as) SAVE_AS="$2"; shift 2 ;;
    -h|--help)
      echo "NeuralWave E2E Streaming Inference"
      echo "Usage: $0 [options]"
      echo ""
      echo "Required options:"
      echo "  --spectrum-dir PATH        Directory of spectrum files (GRIB or NC)"
      echo "  --wave-nc PATH             Path to ERA5 wave NetCDF"
      echo "  --wind-nc PATH             Path to ERA5 wind NetCDF"
      echo "  --start-date DATETIME      Start datetime (e.g., '2023-01-01 00:00:00')"
      echo "  --end-date DATETIME        End datetime (e.g., '2023-12-31 23:00:00')"
      echo "  --config-file PATH         Gin config file"
      echo "  --results-dir PATH         Output directory"
      echo ""
      echo "Optional options:"
      echo "  --model-path PATH          Trained model .pth"
      echo "  --postfix NAME             Results dir postfix"
      echo "  --device DEVICE            cuda:0 | cpu"
      echo "  --compile                  Enable torch.compile"
      echo "  --rescale-forcings         Normalize wind forcings"
      echo "  --norm-stats-path PATH     Normalization stats JSON"
      echo "  --input-norm-path PATH     Input normalization stats JSON"
      echo ""
      echo "E2E specific options:"
      echo "  --checkpoint-time LIST     Comma-separated checkpoint timestamps"
      echo "  --checkpoint-ini-state PATH  Path to checkpoint NC to resume from"
      echo "  --iwp-save-interval N      Save IWP every N steps (default: 1)"
      echo "  --save-iwp-label           Also save label IWP for comparison"
      echo "  --output-params PARAMS     Params to save, e.g. 'swh,mwd,mwp,stokes'"
      echo ""
      echo "Threading pipeline options:"
      echo "  --num-workers N            Post-processing thread pool workers (default: 2)"
      echo "  --max-outstanding N        Max queued post-processing tasks (default: 4)"
      echo "  --no-prefetch              Disable data prefetch thread"
      echo "  --no-async                 Disable async post-processing (serial fallback)"
      echo "  --eval                     Enable runtime timing/congestion monitor"
      echo "  --save-as FORMAT           IWP save format: 'nc' or 'npy' (default: npy)"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

# ---- Required checks ----
if [[ -z "$SPECTRUM_DIR" || -z "$WAVE_NC" || -z "$WIND_NC" || -z "$START_DATE" || -z "$END_DATE" || -z "$CONFIG_FILE" ]]; then
  echo "Error: missing required arguments"; echo "Use --help"; exit 1
fi

# ---- Derive results dir if not provided ----
if [[ -z "$RESULTS_DIR" ]]; then
  CFG_BASE=$(basename "$CONFIG_FILE")
  MODEL_CFG_NAME="${CFG_BASE%.*}"
  RESULTS_DIR="../infer_results/${MODEL_CFG_NAME}${POSTFIX}/e2e_inference"
fi

# ---- Build command ----
CMD="python inference_E2E_thread.py"
CMD="$CMD --spectrum-dir \"$SPECTRUM_DIR\""
CMD="$CMD --wave-nc \"$WAVE_NC\""
CMD="$CMD --wind-nc \"$WIND_NC\""
CMD="$CMD --start-date \"$START_DATE\""
CMD="$CMD --end-date \"$END_DATE\""
CMD="$CMD --config-file \"$CONFIG_FILE\""
CMD="$CMD --results-dir \"$RESULTS_DIR\""
CMD="$CMD --device $DEVICE"

if [[ -n "$MODEL_PATH" ]]; then CMD="$CMD --model-path \"$MODEL_PATH\""; fi
if [[ "$COMPILE" == true ]]; then CMD="$CMD --compile"; fi
if [[ "$RESCALE_FORCINGS" == true ]]; then CMD="$CMD --rescale-forcings"; fi
CMD="$CMD --norm-stats-path \"$NORM_STATS_PATH\""
if [[ -n "$INPUT_NORM_PATH" ]]; then CMD="$CMD --input-norm-path \"$INPUT_NORM_PATH\""; fi

# E2E specific
if [[ -n "$CHECKPOINT_TIME" ]]; then CMD="$CMD --checkpoint-time \"$CHECKPOINT_TIME\""; fi
if [[ -n "$CHECKPOINT_INI_STATE" ]]; then CMD="$CMD --checkpoint-ini-state \"$CHECKPOINT_INI_STATE\""; fi
CMD="$CMD --iwp-save-interval $IWP_SAVE_INTERVAL"
if [[ "$SAVE_IWP_LABEL" == true ]]; then CMD="$CMD --save-iwp-label"; fi
if [[ -n "$OUTPUT_PARAMS" ]]; then CMD="$CMD --output-params \"$OUTPUT_PARAMS\""; fi

# Threading pipeline
CMD="$CMD --num-workers $NUM_WORKERS"
CMD="$CMD --max-outstanding $MAX_OUTSTANDING"
if [[ "$NO_PREFETCH" == true ]]; then CMD="$CMD --no-prefetch"; fi
if [[ "$NO_ASYNC" == true ]]; then CMD="$CMD --no-async"; fi
if [[ "$EVAL" == true ]]; then CMD="$CMD --eval"; fi
if [[ -n "$SAVE_AS" ]]; then CMD="$CMD --save-as $SAVE_AS"; fi

# ---- Print config ----
echo "=========================================="
echo "E2E Streaming Inference Configuration"
echo "=========================================="
echo "Spectrum Dir:         $SPECTRUM_DIR"
echo "Wave NC:              $WAVE_NC"
echo "Wind NC:              $WIND_NC"
echo "Start Date:           $START_DATE"
echo "End Date:             $END_DATE"
echo "Model Path:           $MODEL_PATH"
echo "Config File:          $CONFIG_FILE"
echo "Results Dir:          $RESULTS_DIR"
echo "Device:               $DEVICE"
echo "Compile:              $COMPILE"
echo "Rescale Forcings:     $RESCALE_FORCINGS"
echo "Norm Stats Path:      $NORM_STATS_PATH"
echo "Input Norm Path:      $INPUT_NORM_PATH"
echo "------------------------------------------"
echo "Checkpoint Time:      $CHECKPOINT_TIME"
echo "Checkpoint Ini State: $CHECKPOINT_INI_STATE"
echo "IWP Save Interval:    $IWP_SAVE_INTERVAL"
echo "Save IWP Label:       $SAVE_IWP_LABEL"
echo "Output Params:        $OUTPUT_PARAMS"
echo "------------------------------------------"
echo "Num Workers:          $NUM_WORKERS"
echo "Max Outstanding:      $MAX_OUTSTANDING"
echo "No Prefetch:          $NO_PREFETCH"
echo "No Async:             $NO_ASYNC"
echo "Eval Monitor:         $EVAL"
echo "Save As:              $SAVE_AS"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

# ---- Execute ----
eval $CMD
