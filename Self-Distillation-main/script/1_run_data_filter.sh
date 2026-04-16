#!/bin/bash

ROOT_DIR=./plot_output

# Define the list of tasks to process
TASKS=(
    "sciworld_train"
    "babyai_train"
    "textcraft_train"
    "alfworld_train"
)

# Loop through each task in the list
for TASK_NAME in "${TASKS[@]}"; do
    echo "Processing Task: $TASK_NAME"
    
    # Construct the input JSON path
    # Assuming directory structure: plot_output/Qwen2.5-3B-Instruct_<TASK_NAME>/<TASK_NAME>_full_results.json
    INPUT_FILE="${ROOT_DIR}/Qwen2.5-3B-Instruct_${TASK_NAME}/${TASK_NAME}_full_results.json"
    OUTPUT_DIR="${ROOT_DIR}/Filterv1/Qwen2.5-3B-Instruct_${TASK_NAME}_filtered"
    
    # Create output directory if it doesn't exist
    mkdir -p "$OUTPUT_DIR"
    
    # Check if input file exists
    if [ ! -f "$INPUT_FILE" ]; then
        echo "Warning: Input file not found: $INPUT_FILE"
        echo "Skipping $TASK_NAME..."
        echo "--------------------------------"
        continue
    fi
    
    echo "  Input: $INPUT_FILE"
    echo "  Output: $OUTPUT_DIR"
    
    python3 1_data_filter_selection.py \
        --data_path "$INPUT_FILE" \
        --output_dir "$OUTPUT_DIR" \
        --task_name "$TASK_NAME" \
        --weight_logp 1.0 \
        --weight_kl 1.0 \
        --weight_entropy 0.5 \
        --retention_ratio 0.3 \
        --normalization z-score
        
    echo "--------------------------------"
done
