#!/bin/bash

# Neural Wave Model Training (source data) Script
# Usage: bash scripts/run_train_from_source.sh [options]

# Default configuration (edit as needed)
# Provide multiple regions as a JSON object mapping region name -> spectrum root
SPECTRUM_DIRS="{'SouthChinaSea':'../WaveDataProcess/data/SouthChinaSea/wave_spectrum_nc_2022','EastPacific':'../WaveDataProcess/data/EastPacificSpec/wave_spectrum_nc_2022','SouthIndianOcean':'../WaveDataProcess/data/SouthIndianOceanSpec_clipped/wave_spectrum_nc_2022'}"
WAVE_NC="../WaveDataProcess/data/ERA5_2022_wave_global.nc"
WIND_NC="../WaveDataProcess/data/ERA5_2022_wind_global.nc"
START_DATE="2022-01-01 00:00:00"
END_DATE="2022-12-31 23:00:00"
CONFIG_FILE="./model_configs/model_unetParam_c5.gin"
SAVE_DIR="../saved_models/case_c9_allRegions"
#SAVE_DIR="../saved_models/use_SCS_FullYear/input_norm/model_mlpParam_c5_sdnEmb2_NNTend"

DEVICE="cuda:3"
LEAD_TIME=3
BATCH_SIZE=1
REGION_BATCH_SIZES="{'SouthChinaSea':6,'EastPacific':1,'SouthIndianOcean':2}"  # Optional per-region override, e.g., {'SouthChinaSea':4,'EastPacific':1}
EPOCHS=200
LEARNING_RATE=5e-4
PATIENCE=40
TRAIN_SPLIT_RATIO=0.9
NUM_WORKERS=8
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_train_norm_stats.json"
SPARSE_MASK_PATH=""
# Per-region freq-wise spectrum normalization JSON object (region -> NetCDF path)
SPEC_NORM_PATHS="{'SouthChinaSea':'../WaveDataProcess/normalization_params/freq_wise_norm_SouthChinaSea_2022.nc','EastPacific':'../WaveDataProcess/normalization_params/freq_wise_norm_EastPacificSpec_2022.nc','SouthIndianOcean':'../WaveDataProcess/normalization_params/freq_wise_norm_SouthIndianOceanSpec_2022.nc'}"
CHECKPOINT=""
CACHE_ROOT=""  # leave empty to use default: <repo parent>/cache_from_source
#INPUT_NORM_PATH="../input_norm/model_mlpParam_c5_sdnEmb2_NNTend_SCS_FY.json"
#INPUT_NORM_PATH="../input_norm/model_unetParam_c5_norm.json"
INPUT_NORM_PATH=""

# Freeze options
FREEZE_CLASSES=""   # e.g. NeuralThetaTendency,NeuralKTendency
FREEZE_ATTR=""       # optional; empty to freeze whole module

# Reproducibility
SEED=16
DETERMINISTIC=false

# Compilation
COMPILE=true   # default torch.compile on; use --no-compile to disable

print_help() {
    echo "Neural Wave Model Training (source data) Script"
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  --spectrum-dirs JSON       JSON dict region->spectrum root (GRIB/NC)"
    echo "  --wave-nc PATH             ERA5 wave NetCDF path"
    echo "  --wind-nc PATH             ERA5 wind NetCDF path"
    echo "  --start-date STRING        Start datetime (e.g., '2022-01-01 00:00:00')"
    echo "  --end-date STRING          End datetime"
    echo "  --config-file PATH         Gin configuration file"
    echo "  --save-dir PATH            Directory to save model"
    echo "  --lead-time N              Lead time (default: 3)"
    echo "  --batch-size N             Batch size (default: 8)"
    echo "  --region-batch-sizes JSON  JSON dict region->batch size (overrides global batch size per region)"
    echo "  --epochs N                 Epochs (default: 50)"
    echo "  --learning-rate FLOAT      Learning rate (default: 5e-4)"
    echo "  --patience N               Early stopping patience (default: 10)"
    echo "  --train-split-ratio FLOAT  Train/val split ratio (default: 0.9)"
    echo "  --num-workers N            DataLoader workers (default: 8)"
    echo "  --device DEVICE            Device (default: cuda:0)"
    echo "  --rescale-forcings         Enable normalization of forcings"
    echo "  --norm-stats-path PATH     Path to normalization stats JSON"
    echo "  --spec-norm-paths JSON     JSON dict region->per-frequency spectrum normalization NetCDF"
    echo "  --sparse-mask-path PATH    Path to sparse mask (.nc)"
    echo "  --checkpoint PATH          Checkpoint to resume"
    echo "  --cache-root PATH          Cache root (default: <repo parent>/cache_from_source)"
    echo "  --input-norm-path PATH     Path to MLP input normalization stats (JSON)"
    echo "  --freeze-classes LIST      Comma-separated class names to freeze"
    echo "  --freeze-attr NAME         Submodule attribute to freeze (optional)"
    echo "  --seed N                   Global seed (default: 42)"
    echo "  --deterministic            Enable deterministic algorithms"
    echo "  --no-compile               Disable torch.compile (default is enabled)"
    echo "  -h, --help                 Show this help message"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --spectrum-dirs)
            SPECTRUM_DIRS="$2"; shift 2 ;;
        --wave-nc)
            WAVE_NC="$2"; shift 2 ;;
        --wind-nc)
            WIND_NC="$2"; shift 2 ;;
        --start-date)
            START_DATE="$2"; shift 2 ;;
        --end-date)
            END_DATE="$2"; shift 2 ;;
        --config-file)
            CONFIG_FILE="$2"; shift 2 ;;
        --save-dir)
            SAVE_DIR="$2"; shift 2 ;;
        --lead-time)
            LEAD_TIME="$2"; shift 2 ;;
        --batch-size)
            BATCH_SIZE="$2"; shift 2 ;;
        --region-batch-sizes)
            REGION_BATCH_SIZES="$2"; shift 2 ;;
        --epochs)
            EPOCHS="$2"; shift 2 ;;
        --learning-rate)
            LEARNING_RATE="$2"; shift 2 ;;
        --patience)
            PATIENCE="$2"; shift 2 ;;
        --train-split-ratio)
            TRAIN_SPLIT_RATIO="$2"; shift 2 ;;
        --num-workers)
            NUM_WORKERS="$2"; shift 2 ;;
        --device)
            DEVICE="$2"; shift 2 ;;
        --rescale-forcings)
            RESCALE_FORCINGS=true; shift ;;
        --norm-stats-path)
            NORM_STATS_PATH="$2"; shift 2 ;;
        --spec-norm-paths)
            SPEC_NORM_PATHS="$2"; shift 2 ;;
        --sparse-mask-path)
            SPARSE_MASK_PATH="$2"; shift 2 ;;
        --checkpoint)
            CHECKPOINT="$2"; shift 2 ;;
        --cache-root)
            CACHE_ROOT="$2"; shift 2 ;;
        --input-norm-path)
            INPUT_NORM_PATH="$2"; shift 2 ;;
        --freeze-classes)
            FREEZE_CLASSES="$2"; shift 2 ;;
        --freeze-attr)
            FREEZE_ATTR="$2"; shift 2 ;;
        --seed)
            SEED="$2"; shift 2 ;;
        --deterministic)
            DETERMINISTIC=true; shift ;;
        --no-compile)
            COMPILE=false; shift ;;
        -h|--help)
            print_help; exit 0 ;;
        *)
            echo "Unknown option: $1"; echo "Use --help for usage information"; exit 1 ;;
    esac
done

# Build command
CMD="python train_from_multisource.py"
CMD+=" --spectrum-dirs \"$SPECTRUM_DIRS\""
CMD+=" --wave-nc \"$WAVE_NC\""
CMD+=" --wind-nc \"$WIND_NC\""
CMD+=" --start-date \"$START_DATE\""
CMD+=" --end-date \"$END_DATE\""
CMD+=" --config-file \"$CONFIG_FILE\""
CMD+=" --lead-time $LEAD_TIME"
CMD+=" --batch-size $BATCH_SIZE"
if [[ -n "$REGION_BATCH_SIZES" ]]; then
    CMD+=" --region-batch-sizes \"$REGION_BATCH_SIZES\""
fi
CMD+=" --epochs $EPOCHS"
CMD+=" --learning-rate $LEARNING_RATE"
CMD+=" --patience $PATIENCE"
CMD+=" --train-split-ratio $TRAIN_SPLIT_RATIO"
CMD+=" --num-workers $NUM_WORKERS"
CMD+=" --device $DEVICE"
CMD+=" --norm-stats-path \"$NORM_STATS_PATH\""
CMD+=" --seed $SEED"

if [[ -n "$SAVE_DIR" ]]; then
    CMD+=" --save-dir \"$SAVE_DIR\""
fi
if [[ "$RESCALE_FORCINGS" == true ]]; then
    CMD+=" --rescale-forcings"
fi
if [[ -n "$SPARSE_MASK_PATH" ]]; then
    CMD+=" --sparse-mask-path \"$SPARSE_MASK_PATH\""
fi
if [[ -n "$SPEC_NORM_PATHS" ]]; then
    CMD+=" --spec-norm-paths \"$SPEC_NORM_PATHS\""
fi
if [[ -n "$CHECKPOINT" ]]; then
    CMD+=" --checkpoint \"$CHECKPOINT\""
fi
if [[ -n "$CACHE_ROOT" ]]; then
    CMD+=" --cache-root \"$CACHE_ROOT\""
fi
if [[ -n "$INPUT_NORM_PATH" ]]; then
    CMD+=" --input-norm-path \"$INPUT_NORM_PATH\""
fi
if [[ -n "$FREEZE_CLASSES" ]]; then
    CMD+=" --freeze-classes \"$FREEZE_CLASSES\""
fi
if [[ -n "$FREEZE_ATTR" ]]; then
    CMD+=" --freeze-attr \"$FREEZE_ATTR\""
fi
if [[ "$DETERMINISTIC" == true ]]; then
    CMD+=" --deterministic"
fi
if [[ "$COMPILE" == false ]]; then
    CMD+=" --no-compile"
fi

# Print configuration
echo "=========================================="
echo "Neural Wave Model Training (Source) Config"
echo "=========================================="
echo "Spectrum Dirs: $SPECTRUM_DIRS"
echo "Wave NC: $WAVE_NC"
echo "Wind NC: $WIND_NC"
echo "Start Date: $START_DATE"
echo "End Date: $END_DATE"
echo "Config File: $CONFIG_FILE"
echo "Save Dir: $SAVE_DIR"
echo "Lead Time: $LEAD_TIME"
echo "Batch Size: $BATCH_SIZE"
echo "Region Batch Sizes: ${REGION_BATCH_SIZES:-<none>}"
echo "Epochs: $EPOCHS"
echo "Learning Rate: $LEARNING_RATE"
echo "Patience: $PATIENCE"
echo "Train Split: $TRAIN_SPLIT_RATIO"
echo "Workers: $NUM_WORKERS"
echo "Device: $DEVICE"
echo "Rescale Forcings: $RESCALE_FORCINGS"
echo "Norm Stats Path: $NORM_STATS_PATH"
echo "Spec Norm Paths: ${SPEC_NORM_PATHS:-<none>}"
echo "Sparse Mask Path: ${SPARSE_MASK_PATH:-<none>}"
echo "Checkpoint: ${CHECKPOINT:-<none>}"
echo "Cache Root: ${CACHE_ROOT:-<default>}"
echo "Input Norm Path: ${INPUT_NORM_PATH:-<none>}"
echo "Freeze Classes: ${FREEZE_CLASSES:-<none>}"
echo "Freeze Attr: ${FREEZE_ATTR:-<none>}"
echo "Seed: $SEED"
echo "Deterministic: $DETERMINISTIC"
echo "Compile: $COMPILE"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

# Execute training
eval $CMD
