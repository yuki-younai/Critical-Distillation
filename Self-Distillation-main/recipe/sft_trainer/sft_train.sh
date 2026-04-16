export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUM_GPU=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)
export num_processes=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)

#0.
MODEL_PATH="/data/szs/share/Qwen2.5-7B-Instruct"
Base_Name=$(basename $MODEL_PATH)
DATASET_PATH="data/agent_trajl-sft"
OUTPUT_DIR="/data/szs/share/gwy/Agent-Distillation/SFT_${Base_Name}"
mkdir -p "$OUTPUT_DIR"
#1.定义Python文件的启动路径
SCRIPT_DIR="$(cd "$(dirname "$0")" &>/dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "${SCRIPT_DIR}")")"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
#2.将本启动脚本进行备份
SCRIPT_NAME=$(basename "$0")
DESTINATION_PATH="$OUTPUT_DIR/$SCRIPT_NAME"
cp "${SCRIPT_DIR}/${SCRIPT_NAME}" "$DESTINATION_PATH"


accelerate launch --main_process_port 29501 --config_file=trl/accelerate_configs/zero3.yaml \
            --num_processes=$num_processes "${SCRIPT_DIR}/sft_main.py" \
            --model_name_or_path $MODEL_PATH \
            --dataset_name $DATASET_PATH \
            --torch_dtype "bfloat16" \
            --attn_implementation flash_attention_2 \
            --use_peft False \
            --bf16 True \
            --load_in_8bit False \
            --load_in_4bit False \
            --num_train_epochs 3 \
            --max_seq_length 8192 \
            --per_device_train_batch_size 8 \
            --gradient_accumulation_steps 4 \
            --gradient_checkpointing True \
            --assistant_only_loss True \
            --loss_type nll \
            --packing \
            --learning_rate 2.0e-5 \
            --optim "adamw_torch" \
            --lr_scheduler_type "cosine" \
            --warmup_ratio 0.1 \
            --logging_steps 100 \
            --save_strategy "epoch" \
            --report_to "none" \
            --output_dir $OUTPUT_DIR >> training_SFT_$Base_Name.log 2>&1



























