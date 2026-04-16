export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NUM_GPU=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)
export num_processes=$(expr length "$CUDA_VISIBLE_DEVICES" / 2 + 1)
export VLLM_SKIP_P2P_CHECK=1

export WANDB_API_KEY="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"
export WANDB_MODE="${WANDB_MODE:-offline}"
if [ "${WANDB_MODE}" != "offline" ] && [ "${WANDB_MODE}" != "disabled" ]; then
    if [ -n "${WANDB_API_KEY:-}" ]; then
        wandb login --relogin "${WANDB_API_KEY}"
    else
        wandb login
    fi
fi
#/data/szs/share/Qwen2.5-7B-Instruct
#/data/szs/250010072/public/models/Qwen2.5-3B-Instruct
#/data/szs/share/Qwen3-4B
MODEL_PATH="/data/szs/share/Qwen2.5-7B-Instruct"
Base_Name=$(basename "$MODEL_PATH")
TRAIN_FILE="data/agent_trajl-v3/train_data.json"
action_split_enabled=True
ALPHA=0.5
FULL_LOGIT_DISTILLATION=True
DISTILLATION_TOPK=100
DISTILLATION_ADD_TAIL=True
DISTILLATION_TOPK_SOURCE="student"

TRAIN_NAME="agent-traj"
DISTILL_TAG="fd${FULL_LOGIT_DISTILLATION}_k${DISTILLATION_TOPK}_tail${DISTILLATION_ADD_TAIL}_src${DISTILLATION_TOPK_SOURCE}_a${ALPHA}"
EXP_NAME="AgentTrajlv5_${Base_Name}_${TRAIN_NAME}_${DISTILL_TAG}_js_action_${action_split_enabled}"
TIMESTAMP=$(date +%Y%m%d%H%M%S)
RUN_NAME="${EXP_NAME}_${TIMESTAMP}"

OUTPUT_DIR="/data/szs/share/gwy/Agent-Distillation/${RUN_NAME}"
mkdir -p "$OUTPUT_DIR"
#1.定义Python文件的启动路径
SCRIPT_DIR="$(cd "$(dirname "$0")" &>/dev/null && pwd)"
ROOT_DIR="$(dirname "$(dirname "${SCRIPT_DIR}")")"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
#2.将本启动脚本进行备份
SCRIPT_NAME=$(basename "$0")
DESTINATION_PATH="$OUTPUT_DIR/$SCRIPT_NAME"
cp "${SCRIPT_DIR}/${SCRIPT_NAME}" "$DESTINATION_PATH"

# Set WandB project name
export WANDB_PROJECT="Agent-Distillation"
LOG_FILE="${OUTPUT_DIR}/${RUN_NAME}.log"

python3 -m accelerate.commands.launch --main_process_port 29502 --config_file=trl/accelerate_configs/zero3.yaml \
            --num_processes=$num_processes "${SCRIPT_DIR}/distill_main.py" \
            --model_name_or_path "$MODEL_PATH" \
            --output_dir "$OUTPUT_DIR" \
            --learning_rate 2e-5 \
            --num_train_epochs 1 \
            --use_vllm True \
            --vllm_mode "colocate" \
            --vllm_tensor_parallel_size 4 \
            --vllm_gpu_memory_utilization 0.5 \
            --vllm_enable_sleep_mode True \
            --warmup_ratio 0.1 \
            --lr_scheduler_type "cosine" \
            --logging_steps 1 \
            --bf16 True \
            --fp16 False \
            --per_device_train_batch_size 2 \
            --gradient_accumulation_steps 32 \
            --max_prompt_length 8192 \
            --max_completion_length 2048 \
            --save_steps 1000 \
            --max_grad_norm 1.0 \
            --report_to "wandb" \
            --run_name "$RUN_NAME" \
            --log_completions False \
            --sync_ref_model True \
            --ref_model_sync_steps 1 \
            --ref_model_mixup_alpha 0.01 \
            --alpha "$ALPHA" \
            --full_logit_distillation "$FULL_LOGIT_DISTILLATION" \
            --distillation_topk "$DISTILLATION_TOPK" \
            --distillation_add_tail "$DISTILLATION_ADD_TAIL" \
            --distillation_topk_source "$DISTILLATION_TOPK_SOURCE" \
            --vllm_importance_sampling_correction True \
            --num_loss_tokens_to_skip 3 \
            --action_split_enabled "$action_split_enabled" \
            --train_file "$TRAIN_FILE" >> "$LOG_FILE" 2>&1
