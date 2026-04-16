#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_PATH="${1:-data/agent_trajl-v3/babyai_train.json}"
MODEL_PATH="${2:-"/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"}"
OUTPUT_DIR="${3:-plot_output}"
PREFIX="${4:-babyai_train}"


python "$SCRIPT_DIR/1_sft_logp_filter.py" \
  --dataset_path "$DATASET_PATH" \
  --model_path "$MODEL_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --prefix "$PREFIX"















