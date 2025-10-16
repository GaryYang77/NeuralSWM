#!/bin/bash

################################################################################
#                          Learning Rate Experiment                           #
################################################################################
# Creation Date: 2025-01-25
# Author: Yang
# 
# Experiment Description:
#   Testing different learning rates to find optimal training configuration
#   for the neural wave model and evaluate convergence behavior.
#
################################################################################

# === WORKING DIRECTORY CONFIGURATION ===
WORK_DIR=~/ygy_proj/NeuralWave

################################################################################
#                    ★ EXPERIMENT CONFIGURATION (MODIFY HERE) ★               #
################################################################################

# === EXPERIMENT IDENTIFICATION ===
EXPERIMENT_NAME="learning_rate_comparison"

# === EXPERIMENTAL VARIABLES ===
LEARNING_RATES=(
    "1e-3"
    "5e-4"
    "1e-4"
    "5e-5"
    "1e-5"
)

# === FIXED PARAMETERS (Usually don't need to change) ===
# Data configuration
DATA_PATH="$WORK_DIR/data/E2EWaveDataset_train.nc"
VALIDATE_DATA_PATH="$WORK_DIR/data/E2EWaveDataset_validate.nc"
CONFIG_FILE="$WORK_DIR/model_configs/model_cnnfusion.gin"

# Training parameters
TRAIN_LEAD_TIME=3
BATCH_SIZE=8
EPOCHS=50
LEARNING_RATE=""   # As experimented with different configs
PATIENCE=10
TRAIN_SPLIT_RATIO=0.9
NUM_WORKERS=8
DEVICE="cuda:1"
USE_NPY=false
RESCALE_FORCINGS=false
NORM_STATS_PATH="$WORK_DIR/data/data_train_norm_stats.json"

# Inference parameters
INFER_LEAD_TIME=48
INFER_BATCH_SIZE=8
SAMPLE_INDICES="0:4200:6"
VIZ_SAMPLES="0,360,720,1080"
INFER_RESCALE_FORCINGS=false
INFER_NORM_STATS_PATH="$WORK_DIR/data/data_validate_norm_stats.json"

################################################################################
#                        ★ EXPERIMENT LOGIC (MODIFY HERE) ★                  #
################################################################################

# Function to initialize experiment directory (find existing or create new)
initialize_experiment_dir() {
    local exp_name="$1"
    
    # Look for existing experiment directories
    if [[ -d "$WORK_DIR/experiment_results" ]]; then
        local latest_dir=$(find "$WORK_DIR/experiment_results" -maxdepth 1 -name "${exp_name}_*" -type d 2>/dev/null | sort | tail -1)
        
        if [[ -n "$latest_dir" ]]; then
            EXPERIMENT_DIR="$latest_dir"
            EXPERIMENT_DATE=$(basename "$EXPERIMENT_DIR" | sed "s/${exp_name}_//")
            echo "=========================================="
            echo "🔄 RESUMING EXISTING EXPERIMENT"
            echo "=========================================="
            echo "Found existing experiment directory: $EXPERIMENT_DIR"
            echo "Experiment will resume from where it left off."
            echo "=========================================="
            return 0
        fi
    fi
    
    # No existing directory found, create new one
    EXPERIMENT_DATE=$(date +"%Y%m%d_%H%M%S")
    EXPERIMENT_DIR="$WORK_DIR/experiment_results/${exp_name}_${EXPERIMENT_DATE}"
    echo "=========================================="
    echo "🆕 CREATING NEW EXPERIMENT"
    echo "=========================================="
    echo "No existing experiment found. Creating new experiment directory."
    echo "=========================================="
    return 0
}

# Function to setup experiment directory structure
setup_experiment_dir() {
    echo "=========================================="
    echo "Setting up experiment directory..."
    echo "=========================================="
    mkdir -p "$EXPERIMENT_DIR"
    mkdir -p "$EXPERIMENT_DIR/models"
    mkdir -p "$EXPERIMENT_DIR/inference_results"
    mkdir -p "$EXPERIMENT_DIR/logs"
    mkdir -p "$EXPERIMENT_DIR/status"
    
    # Save experiment configuration
    cat > "$EXPERIMENT_DIR/experiment_config.txt" << EOF
Experiment Name: $EXPERIMENT_NAME
Experiment Date: $EXPERIMENT_DATE
Experiment Directory: $EXPERIMENT_DIR

Fixed Parameters:
- Data Path: $DATA_PATH
- Validation Data: $VALIDATE_DATA_PATH
- Config File: $CONFIG_FILE
- Train Lead Time: $TRAIN_LEAD_TIME
- Inference Lead Time: $INFER_LEAD_TIME
- Batch Size: $BATCH_SIZE
- Epochs: $EPOCHS
- Patience: $PATIENCE
- Train Split Ratio: $TRAIN_SPLIT_RATIO
- Number Workers: $NUM_WORKERS
- Device: $DEVICE
- Use NPY: $USE_NPY
- Rescale Forcings: $RESCALE_FORCINGS
- Norm Stats Path: $NORM_STATS_PATH
- Inference Batch Size: $INFER_BATCH_SIZE
- Sample Indices: $SAMPLE_INDICES
- Visualization Samples: $VIZ_SAMPLES
- Inference Rescale Forcings: $INFER_RESCALE_FORCINGS
- Inference Norm Stats Path: $INFER_NORM_STATS_PATH

Variable Parameters:
- Learning Rates: ${LEARNING_RATES[@]}

Generated on: $(date)
EOF
    
    echo "Experiment directory created: $EXPERIMENT_DIR"
    echo "Experiment configuration saved."
}

# Function to run single experiment iteration
run_single_experiment() {
    local learning_rate="$1"
    local lr_name=$(echo "$learning_rate" | sed 's/e-/e/' | sed 's/-//g')
    
    echo ""
    echo "=========================================="
    echo "Processing experiment: Learning Rate $learning_rate"
    echo "=========================================="

    # Define paths for status/finish files
    local status_dir="$EXPERIMENT_DIR/status"
    local train_finish_file="$status_dir/train_lr_${lr_name}.finish"
    local infer_finish_file="$status_dir/infer_lr_${lr_name}.finish"
    
    # Set up other paths for this specific iteration
    local model_save_dir="$EXPERIMENT_DIR/models/lr_${lr_name}"
    local infer_results_dir="$EXPERIMENT_DIR/inference_results/lr_${lr_name}"
    local train_log_file="$EXPERIMENT_DIR/logs/train_lr_${lr_name}.log"
    local infer_log_file="$EXPERIMENT_DIR/logs/infer_lr_${lr_name}.log"
    
    # Change to working directory
    cd "$WORK_DIR"
    
    # --- TRAINING STEP WITH FINISH FILE CHECK ---
    if [[ -f "$train_finish_file" ]]; then
        echo "✅ Training for learning rate $learning_rate already marked as complete. Skipping."
    else
        echo "Starting training with learning rate $learning_rate..."
        bash "$WORK_DIR/scripts/run_train.sh" \
            --data-path "$DATA_PATH" \
            --config-file "$CONFIG_FILE" \
            --save-dir "$model_save_dir" \
            --lead-time $TRAIN_LEAD_TIME \
            --batch-size $BATCH_SIZE \
            --epochs $EPOCHS \
            --learning-rate $learning_rate \
            --patience $PATIENCE \
            --train-split-ratio $TRAIN_SPLIT_RATIO \
            --num-workers $NUM_WORKERS \
            --device $DEVICE \
            $([ "$RESCALE_FORCINGS" = true ] && echo "--rescale-forcings") \
            --norm-stats-path "$NORM_STATS_PATH" \
            2>&1 | tee "$train_log_file"
        
        if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
            echo "✅ Training for learning rate $learning_rate succeeded."
            touch "$train_finish_file"
        else
            echo "❌ Training failed for learning rate $learning_rate."
            return 1
        fi
    fi
    
    # --- INFERENCE STEP WITH FINISH FILE CHECK ---
    if [[ -f "$infer_finish_file" ]]; then
        echo "✅ Inference for learning rate $learning_rate already marked as complete. Skipping."
    else
        if [[ ! -f "$train_finish_file" ]]; then
            echo "❌ Cannot start inference for learning rate $learning_rate: Training is not marked as complete."
            return 1
        fi

        echo "Starting inference for learning rate $learning_rate..."
        bash "$WORK_DIR/scripts/run_infer.sh" \
            --data-path "$VALIDATE_DATA_PATH" \
            --model-path "$model_save_dir/best_model.pth" \
            --config-file "$CONFIG_FILE" \
            --results-dir "$infer_results_dir" \
            --batch-size $INFER_BATCH_SIZE \
            --lead-time $INFER_LEAD_TIME \
            --device $DEVICE \
            --sample-indices "$SAMPLE_INDICES" \
            --viz-samples "$VIZ_SAMPLES" \
            $([ "$INFER_RESCALE_FORCINGS" = true ] && echo "--rescale-forcings") \
            --norm-stats-path "$INFER_NORM_STATS_PATH" \
            2>&1 | tee "$infer_log_file"
        
        if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
            echo "✅ Inference for learning rate $learning_rate succeeded."
            touch "$infer_finish_file"
        else
            echo "❌ Inference failed for learning rate $learning_rate."
            return 1
        fi
    fi
    
    echo "✅ Completed all steps for learning rate: $learning_rate"
    return 0
}

# Function to run main experiment loop
run_experiment_loop() {
    local successful=0
    local failed=0
    
    # ★ MAIN EXPERIMENT LOOP - Modify iteration logic here if needed ★
    for learning_rate in "${LEARNING_RATES[@]}"; do
        if run_single_experiment "$learning_rate"; then
            ((successful++))
        else
            ((failed++))
        fi
    done
    
    echo "Experiments completed: $successful successful, $failed failed"
    return $failed
}

################################################################################
#              🔒 FIXED INFRASTRUCTURE (DO NOT MODIFY BELOW) 🔒              #
################################################################################

# Auto-generate experiment directory with timestamp
EXPERIMENT_DATE=""
EXPERIMENT_DIR=""

# Function to check if experiment already exists
check_experiment_exists() {
    local exp_name="$1"
    if [[ -d "$WORK_DIR/experiment_results" ]]; then
        local existing_dirs=$(find "$WORK_DIR/experiment_results" -maxdepth 1 -name "${exp_name}_*" -type d 2>/dev/null | wc -l)
        if [[ $existing_dirs -gt 0 ]]; then
            echo "=========================================="
            echo "⚠️  EXPERIMENT CONFLICT DETECTED"
            echo "=========================================="
            echo "Experiment name '${exp_name}' already exists in local records:"
            find "$WORK_DIR/experiment_results" -maxdepth 1 -name "${exp_name}_*" -type d 2>/dev/null
            echo ""
            echo "Please either:"
            echo "  1. Choose a different EXPERIMENT_NAME"
            echo "  2. Remove existing experiment results"
            echo "  3. Wait for next timestamp"
            echo "=========================================="
            echo "Experiment terminated to prevent data conflict."
            echo "=========================================="
            exit 1
        fi
    fi
}

# Function to generate experiment summary
generate_experiment_summary() {
    echo ""
    echo "=========================================="
    echo "Generating experiment summary..."
    echo "=========================================="
    
    local summary_file="$EXPERIMENT_DIR/experiment_summary.txt"
    
    cat > "$summary_file" << EOF
Learning Rate Experiment Summary
================================
Experiment Name: $EXPERIMENT_NAME
Experiment Date: $EXPERIMENT_DATE
Total Learning Rates Tested: ${#LEARNING_RATES[@]}

Experiment Results:
EOF
    
    for learning_rate in "${LEARNING_RATES[@]}"; do
        local lr_name=$(echo "$learning_rate" | sed 's/e-/e/' | sed 's/-//g')
        local model_dir="$EXPERIMENT_DIR/models/lr_${lr_name}"
        local infer_dir="$EXPERIMENT_DIR/inference_results/lr_${lr_name}"
        
        echo "" >> "$summary_file"
        echo "Learning Rate: $learning_rate" >> "$summary_file"
        echo "Directory Name: lr_${lr_name}" >> "$summary_file"
        
        if [[ -f "$model_dir/best_model.pth" ]]; then
            echo "Training: ✅ SUCCESS" >> "$summary_file"
            echo "Model Path: $model_dir/best_model.pth" >> "$summary_file"
        else
            echo "Training: ❌ FAILED" >> "$summary_file"
        fi
        
        if [[ -d "$infer_dir/visualizations" ]]; then
            echo "Inference: ✅ SUCCESS" >> "$summary_file"
            echo "Results Path: $infer_dir" >> "$summary_file"
        else
            echo "Inference: ❌ FAILED" >> "$summary_file"
        fi
        
        echo "---" >> "$summary_file"
    done
    
    echo "" >> "$summary_file"
    echo "Experiment completed on: $(date)" >> "$summary_file"
    
    echo "Experiment summary saved to: $summary_file"
}

################################################################################
#                              MAIN EXECUTION                                 #
################################################################################

# Change to working directory at the beginning
cd "$WORK_DIR"

echo "=========================================="
echo "🚀 Learning Rate Experiment"
echo "=========================================="
echo "Experiment: $EXPERIMENT_NAME"
echo "Date: $EXPERIMENT_DATE"
echo "Learning rates to test: ${#LEARNING_RATES[@]}"
echo "Expected experiment directory: $EXPERIMENT_DIR"

# Pre-flight checks
initialize_experiment_dir "$EXPERIMENT_NAME"
setup_experiment_dir

# Record experiment start time
EXPERIMENT_START_TIME=$(date)
echo "Experiment started at: $EXPERIMENT_START_TIME"

# Run main experiment
if run_experiment_loop; then
    echo "🎉 All experiments completed successfully!"
    FINAL_STATUS=0
else
    echo "⚠️  Some experiments failed. Check individual log files for details."
    FINAL_STATUS=1
fi

# Generate summary and finish
generate_experiment_summary
EXPERIMENT_END_TIME=$(date)

echo ""
echo "=========================================="
echo "🏁 Experiment Completed"
echo "=========================================="
echo "Experiment: $EXPERIMENT_NAME"
echo "Started: $EXPERIMENT_START_TIME"
echo "Completed: $EXPERIMENT_END_TIME"
echo "Results Directory: $EXPERIMENT_DIR"
echo "=========================================="

exit $FINAL_STATUS
