#!/bin/bash

################################################################################
#                          Sparse Spectrum Experiment                          #
################################################################################
# Creation Date: 2025-10-25
# Author: Yang
# 
# Experiment Description:
#   Testing different sparse spectrum configurations by varying gin configuration files
#   to evaluate model performance across different neural network designs.
#
################################################################################

# === WORKING DIRECTORY CONFIGURATION ===
WORK_DIR=~/ygy_proj/NeuralWave

################################################################################
#                    ★ EXPERIMENT CONFIGURATION (MODIFY HERE) ★               #
################################################################################

# === EXPERIMENT IDENTIFICATION ===
EXPERIMENT_NAME="sparse_spectrum_mlp_nowaden_comparison"

# === EXPERIMENTAL VARIABLES (★ MODIFY THESE FOR YOUR EXPERIMENT ★) ===
DENSITIES=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
SPARSE_MASK_FILES=(
    "$WORK_DIR/sparse_masks/sparse_mask_density10_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density20_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density30_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density40_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density50_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density60_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density70_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density80_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density90_seed42.nc"
    "$WORK_DIR/sparse_masks/sparse_mask_density100_seed42.nc"
)

# === FIXED PARAMETERS (Usually don't need to change) ===
# Data configuration
DATA_PATH="$WORK_DIR/data/E2EWaveDataset_train.nc"
VALIDATE_DATA_PATH="$WORK_DIR/data/E2EWaveDataset_validate.nc"
CONFIG_FILE="model_mlpParam_c5.gin"

# Training parameters
TRAIN_LEAD_TIME=3
BATCH_SIZE=4
EPOCHS=50
LEARNING_RATE=5e-4
PATIENCE=10
TRAIN_SPLIT_RATIO=0.9
NUM_WORKERS=8
DEVICE="cuda:6"
USE_NPY=false
RESCALE_FORCINGS=false
NORM_STATS_PATH="$WORK_DIR/data/data_train_norm_stats.json"

# Inference parameters
INFER_LEAD_TIME=48
INFER_BATCH_SIZE=8
SAMPLE_INDICES="0:4200:6"
VIZ_SAMPLES="0:700:60"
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
- Network Config File: $CONFIG_FILE
- Validation Data: $VALIDATE_DATA_PATH
- Train Lead Time: $TRAIN_LEAD_TIME
- Inference Lead Time: $INFER_LEAD_TIME
- Batch Size: $BATCH_SIZE
- Epochs: $EPOCHS
- Learning Rate: $LEARNING_RATE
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
- Densities: ${DENSITIES[@]}
- Sparse Masks:
$(for f in "${SPARSE_MASK_FILES[@]}"; do echo "  - $f"; done)

Generated on: $(date)
EOF
    
    echo "Experiment directory created: $EXPERIMENT_DIR"
    echo "Experiment configuration saved."
}

# Function to run single experiment iteration（按 density & mask 跑一次训练+推理）
run_single_experiment() {
    local density_label="$1"       # 例如：0.1
    local sparse_mask_path="$2"    # 例如：$WORK_DIR/sparse_masks/sparse_mask_density10_seed42.nc
    
    echo ""
    echo "=========================================="
    echo "Processing experiment: density=$density_label"
    echo "Config file: $CONFIG_FILE"
    echo "Sparse mask: $sparse_mask_path"
    echo "=========================================="

    # Define paths for status/finish files
    local status_dir="$EXPERIMENT_DIR/status"
    local density_sanitized=${density_label//./_}   # 将 0.1 -> 0_1 以避免部分工具对点号敏感
    local train_finish_file="$status_dir/train_density_${density_sanitized}.finish"
    local infer_finish_file="$status_dir/infer_density_${density_sanitized}.finish"

    # Set up other paths for this specific iteration
    local model_save_dir="$EXPERIMENT_DIR/models/density_${density_sanitized}"
    local infer_results_dir="$EXPERIMENT_DIR/inference_results/density_${density_sanitized}"
    local train_log_file="$EXPERIMENT_DIR/logs/train_density_${density_sanitized}.log"
    local infer_log_file="$EXPERIMENT_DIR/logs/infer_density_${density_sanitized}.log"
    
    # Change to working directory
    cd "$WORK_DIR"
    
    # --- TRAINING STEP WITH FINISH FILE CHECK ---
    if [[ -f "$train_finish_file" ]]; then
        echo "✅ Training for density=$density_label already marked as complete. Skipping."
    else
        echo "Starting training for density=$density_label..."
        # 直接调用 Python 脚本以传递 sparse mask（保持其它参数不变）
        python "$WORK_DIR/train.py" \
            --data-path "$DATA_PATH" \
            --config-file "$WORK_DIR/model_configs/featureEmb_mlp_nowaden_epm/$CONFIG_FILE" \
            --save-dir "$model_save_dir" \
            --lead-time $TRAIN_LEAD_TIME \
            --batch-size $BATCH_SIZE \
            --epochs $EPOCHS \
            --learning-rate $LEARNING_RATE \
            --patience $PATIENCE \
            --train-split-ratio $TRAIN_SPLIT_RATIO \
            --num-workers $NUM_WORKERS \
            --device $DEVICE \
            $([ "$RESCALE_FORCINGS" = true ] && echo "--rescale-forcings") \
            --norm-stats-path "$NORM_STATS_PATH" \
            --sparse-mask-path "$sparse_mask_path" \
            2>&1 | tee "$train_log_file"
        
        if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
            echo "✅ Training for density=$density_label succeeded."
            touch "$train_finish_file"
        else
            echo "❌ Training failed for density=$density_label."
            return 1
        fi
    fi
    
    # --- INFERENCE STEP WITH FINISH FILE CHECK ---
    if [[ -f "$infer_finish_file" ]]; then
        echo "✅ Inference for density=$density_label already marked as complete. Skipping."
    else
        if [[ ! -f "$train_finish_file" ]]; then
            echo "❌ Cannot start inference for density=$density_label: Training is not marked as complete."
            return 1
        fi

        echo "Starting inference for density=$density_label..."
        bash "$WORK_DIR/scripts/run_infer.sh" \
            --data-path "$VALIDATE_DATA_PATH" \
            --model-path "$model_save_dir/best_model.pth" \
            --config-file "$WORK_DIR/model_configs/featureEmb_mlp_nowaden_epm/$CONFIG_FILE" \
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
            echo "✅ Inference for density=$density_label succeeded."
            touch "$infer_finish_file"
        else
            echo "❌ Inference failed for density=$density_label."
            return 1
        fi
    fi
    
    echo "✅ Completed all steps for experiment: density=$density_label"
    return 0
}

# Function to run main experiment loop
run_experiment_loop() {
    local successful=0
    local failed=0

    # ★ MAIN EXPERIMENT LOOP：遍历不同 density 的 sparse mask ★
    for i in "${!DENSITIES[@]}"; do
        local density="${DENSITIES[$i]}"
        local mask_file="${SPARSE_MASK_FILES[$i]}"
        if run_single_experiment "$density" "$mask_file"; then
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

# Function to generate experiment summary
generate_experiment_summary() {
    echo ""
    echo "=========================================="
    echo "Generating experiment summary..."
    echo "=========================================="
    
    local summary_file="$EXPERIMENT_DIR/experiment_summary.txt"
    
    cat > "$summary_file" << EOF
Sparse Mask Density Experiment Summary
=======================================
Experiment Name: $EXPERIMENT_NAME
Experiment Date: $EXPERIMENT_DATE
Total Densities Tested: ${#DENSITIES[@]}

Experiment Results:
EOF
    
    for i in "${!DENSITIES[@]}"; do
        local density="${DENSITIES[$i]}"
        local density_sanitized=${density//./_}
        local model_dir="$EXPERIMENT_DIR/models/density_${density_sanitized}"
        local infer_dir="$EXPERIMENT_DIR/inference_results/density_${density_sanitized}"
        local mask_file="${SPARSE_MASK_FILES[$i]}"

        echo "" >> "$summary_file"
        echo "Density: $density" >> "$summary_file"
        echo "Sparse Mask: $mask_file" >> "$summary_file"
        echo "Config File: $CONFIG_FILE" >> "$summary_file"
        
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
echo "🚀 Sparse Mask Density Experiment"
echo "=========================================="
echo "Experiment: $EXPERIMENT_NAME"
echo "Date: $EXPERIMENT_DATE"
echo "Densities to test: ${#DENSITIES[@]}"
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
