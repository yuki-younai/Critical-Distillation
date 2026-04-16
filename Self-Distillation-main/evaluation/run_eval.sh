
export CUDA_VISIBLE_DEVICES=0,1,2,3

current_time=$(date +"%Y%m%d_%H%M%S")

#
#Math: "aime24 amc23 math500 minerva olympiad_bench gsm8k"
#stem: "mmlu mmlu_pro gpqa-d supergpqa arc-c" 
#Code: "humaneval mbpp"
#default no_box
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l 2>/dev/null || echo 0)

#/data/szs/250010072/public/models/Qwen2.5-Math-1.5B
#/data/szs/share/Qwen2.5-7B-Instruct
#/data/szs/250010072/public/models/Qwen2.5-3B-Instruct
MODEL_PATHS=(
"/data/szs/share/gwy/Agent-Distillation/ToolUse_Qwen2.5-7B-Instruct_reversekl_8_20260224101146/checkpoint-63"
)
MODEL_NAMES=("ToolUse-SDFT-Reverse-Qwen2.5-7B")
#"aime25 aime24 amc23 math500 minerva olympiad_bench mmlu gpqa-d arc-c"
TASKS_LIST=${2:-"tooluse aime25 aime24 amc23 math500 olympiad_bench arc-c" }
TEMPLATE=${3:-"default"}

export OUTPUT_PATH=${4:-"eval_results"}

for i in $(seq 0 $((${#MODEL_PATHS[@]} - 1)))
do
    MODEL_PATH=${MODEL_PATHS[$i]}
    MODEL_NAME=${MODEL_NAMES[$i]}

    MODEL_OUTPUT_PATH="$OUTPUT_PATH/${MODEL_NAME}_${current_time}"
    if [ ! -d "$MODEL_OUTPUT_PATH" ]; then
        mkdir -p "$MODEL_OUTPUT_PATH"
        echo "目录 $MODEL_OUTPUT_PATH 已创建"
    else
        echo "目录 $MODEL_OUTPUT_PATH 已存在"
    fi
    SCRIPT_NAME=$(basename "$0")
    DESTINATION_PATH="$MODEL_OUTPUT_PATH/$SCRIPT_NAME"
    cp "$0" "$DESTINATION_PATH"

    echo "================================================================="
    echo "启动任务: $TASKS_LIST "
    echo "模型地址: $MODEL_PATH 模板: $TEMPLATE"
    echo "模型名称: $MODEL_NAME"
    echo "================================================================="

    python model_eval.py --model_path $MODEL_PATH \
                        --dataset_name eval-dataset \
                        --output_path  "$MODEL_OUTPUT_PATH" \
                        --template $TEMPLATE \
                        --tasks $TASKS_LIST\
                        --temperature 0.7 \
                        --num_generation 4 \
                        --enable_thinking False \
                        --repeat_num 1 \
                        --tensor_parallel_size 1
done
