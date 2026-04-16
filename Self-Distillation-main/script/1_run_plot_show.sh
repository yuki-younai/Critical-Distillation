#!/bin/bash

# Configuration
# Path to the data file (can be .csv or .json)
# Defaulting to the latest generated JSON file if available, otherwise CSV
# You can manually set DATA_PATH to a specific file
DATA_PATH="/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/plot_output/Qwen2.5-7B-Instruct_textcraft_train/textcraft_train_full_results.json"
task="Qwen2.5-7B-Instruct_textcraft_train"

OUTPUT_DIR="plot_output/$task/plots"
PREFIX="$task"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "Plotting data from: $DATA_PATH"
echo "Output directory: $OUTPUT_DIR"

python3 "$SCRIPT_DIR/1_plot_show.py" \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --prefix "$PREFIX"

echo "Plotting finished."
