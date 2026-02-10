#!/bin/bash

# Neural Wave Model Inference Script
# Usage: bash scripts/run_infer.sh [options]

# Default configuration
DATA_PATH="./data/E2EWaveDataset_validate.nc"
CONFIG_FILE="./model_configs/model_mlpParam_c5_sdnEmb2_NNTend.gin"
MODEL_PATH="./saved_models/model_mlpParam_c5_sdnEmb2_NNTend/stage_whole/best_model_49.pth"
RESULTS_DIR="./infer_results/model_mlpParam_c5_sdnEmb2_NNTend_whole_49"

BATCH_SIZE=8
LEAD_TIME=48
DEVICE="cuda:3"
COMPILE=True

SAMPLE_INDICES=""
VIZ_SAMPLES=""
SAVE_SPECTRA_SAMPLES="0,40"
SAVE_SAMPLE_NC=false
RESCALE_FORCINGS=false
NORM_STATS_PATH="./data/data_validate_norm_stats.json"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data-path)
            DATA_PATH="$2"
            shift 2
            ;;
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --config-file)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --results-dir)
            RESULTS_DIR="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lead-time)
            LEAD_TIME="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --sample-indices)
            SAMPLE_INDICES="$2"
            shift 2
            ;;
        --viz-samples)
            VIZ_SAMPLES="$2"
            shift 2
            ;;
        --save-spectra-samples)
            SAVE_SPECTRA_SAMPLES="$2"
            shift 2
            ;;
        --save-sample-nc)
            SAVE_SAMPLE_NC=false
            shift
            ;;
        --compile)
            COMPILE=true
            shift
            ;;
        --rescale-forcings)
            RESCALE_FORCINGS=true
            shift
            ;;
        --norm-stats-path)
            NORM_STATS_PATH="$2"
            shift 2
            ;;
        -h|--help)
            echo "Neural Wave Model Inference Script"
            echo "Usage: $0 [options]"
            echo ""
            echo "Required options:"
            echo "  --data-path PATH           Path to validation/test data (.nc file)"
            echo "  --config-file PATH         Path to gin configuration file"
            echo "  --results-dir PATH         Directory to save results"
            echo ""
            echo "Optional options:"
            echo "  --model-path PATH          Path to trained model (.pth file, optional)"
            echo "  --batch-size N             Batch size (default: 8)"
            echo "  --lead-time N              Lead time for prediction (default: 48)"
            echo "  --device DEVICE            Device (cuda:0, cuda:1, cpu, default: cuda:0)"
            echo "  --sample-indices INDICES   Sample indices (e.g., '0:4200:6' or '0,100,200')"
            echo "  --viz-samples INDICES      Samples for detailed viz (e.g., '0,500,1000')"
            echo "  --save-spectra-samples INDICES  Samples to save complete spectra (e.g., '0,100,200')"
            echo "  --compile                  Enable model compilation"
            echo "  --rescale-forcings         Use raw normalized forcing values"
            echo "  --norm-stats-path PATH     Path to normalization statistics JSON file"
            echo "  -h, --help                 Show this help message"
            echo ""
            echo "Sample Indices Format Examples:"
            echo "  '0:1000:10'               Process samples 0, 10, 20, ..., 990"
            echo "  ':500:5'                  Process samples 0, 5, 10, ..., 495"
            echo "  '100::'                   Process samples from 100 to end"
            echo "  '0,100,200,500,1000'      Process specific sample indices"
            echo "  ''                        Process all samples (default)"
            echo ""
            echo "Examples:"
            echo "  # Basic inference with all samples"
            echo "  $0 --data-path ./data/test.nc --config-file ./configs/model.gin --results-dir ./results"
            echo ""
            echo "  # Inference with every 10th sample from 0 to 1000"
            echo "  $0 --data-path ./data/test.nc --model-path ./models/best.pth \\"
            echo "     --config-file ./configs/model.gin --results-dir ./results \\"
            echo "     --sample-indices '0:1000:10' --viz-samples '0,100,200,300'"
            echo ""
            echo "  # Inference with specific samples"
            echo "  $0 --data-path ./data/test.nc --config-file ./configs/model.gin \\"
            echo "     --results-dir ./results --sample-indices '0,50,100,150,200'"
            echo ""
            echo "  # CPU inference with compilation"
            echo "  $0 --data-path ./data/test.nc --config-file ./configs/model.gin \\"
            echo "     --results-dir ./results --device cpu --compile"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Check required arguments
if [[ -z "$DATA_PATH" ]]; then
    echo "Error: --data-path is required"
    echo "Use --help for usage information"
    exit 1
fi

if [[ -z "$CONFIG_FILE" ]]; then
    echo "Error: --config-file is required"
    echo "Use --help for usage information"
    exit 1
fi

if [[ -z "$RESULTS_DIR" ]]; then
    echo "Error: --results-dir is required"
    echo "Use --help for usage information"
    exit 1
fi

# Build command
CMD="python inference.py"
CMD="$CMD --data-path \"$DATA_PATH\""
CMD="$CMD --config-file \"$CONFIG_FILE\""
CMD="$CMD --results-dir \"$RESULTS_DIR\""
CMD="$CMD --batch-size $BATCH_SIZE"
CMD="$CMD --lead-time $LEAD_TIME"
CMD="$CMD --device $DEVICE"

if [[ ! -z "$MODEL_PATH" ]]; then
    CMD="$CMD --model-path \"$MODEL_PATH\""
fi

if [[ ! -z "$SAMPLE_INDICES" ]]; then
    CMD="$CMD --sample-indices \"$SAMPLE_INDICES\""
fi

if [[ ! -z "$VIZ_SAMPLES" ]]; then
    CMD="$CMD --viz-samples \"$VIZ_SAMPLES\""
fi

if [[ ! -z "$SAVE_SPECTRA_SAMPLES" ]]; then
    CMD="$CMD --save-spectra-samples \"$SAVE_SPECTRA_SAMPLES\""
fi

if [[ "$SAVE_SAMPLE_NC" == true ]]; then
    CMD="$CMD --save-sample-nc $SAVE_SAMPLE_NC"
fi

if [[ "$NO_COMPILE" == true ]]; then
    CMD="$CMD --no-compile"
fi

if [[ "$RESCALE_FORCINGS" == true ]]; then
    CMD="$CMD --rescale-forcings"
fi

CMD="$CMD --norm-stats-path \"$NORM_STATS_PATH\""

# Print configuration
echo "=========================================="
echo "Neural Wave Model Inference Configuration"
echo "=========================================="
echo "Data Path: $DATA_PATH"
echo "Model Path: $MODEL_PATH"
echo "Config File: $CONFIG_FILE"
echo "Results Dir: $RESULTS_DIR"
echo "Batch Size: $BATCH_SIZE"
echo "Lead Time: $LEAD_TIME"
echo "Device: $DEVICE"
echo "Sample Indices: $SAMPLE_INDICES"
echo "Viz Samples: $VIZ_SAMPLES"
echo "Spectra Samples: $SAVE_SPECTRA_SAMPLES"
echo "Compile: $COMPILE"
echo "Save Sample NC: $SAVE_SAMPLE_NC"
echo "Rescale Forcings: $RESCALE_FORCINGS"
echo "Norm Stats Path: $NORM_STATS_PATH"
echo "=========================================="
echo "Command: $CMD"
echo "=========================================="

# Execute inference
eval $CMD
