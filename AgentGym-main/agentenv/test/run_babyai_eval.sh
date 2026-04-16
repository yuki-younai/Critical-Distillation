export VLLM_USE_MODELSCOPE=0
export CUDA_VISIBLE_DEVICES=2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn

seed="42"

cd ..
cd agentenv-babyai
nohup babyai --host 0.0.0.0 --port 36001 > babyai_server.log 2>&1 &
BABYAI_PID=$!
echo "BabyAI 已启动，PID: $BABYAI_PID"
sleep 10
cd ..
cd agentenv

cleanup() {
    if [ -n "$BABYAI_PID" ]; then
        echo "正在关闭 BabyAI (PID: $BABYAI_PID)..."
        kill $BABYAI_PID
    fi
}
trap cleanup EXIT

#/data/public/model/Qwen2.5-7B-Instruct
#/data3/public/model/Qwen2.5-3B-Instruct
model_path="/data/public/model/Qwen2.5-7B-Instruct"
base_name="Qwen2.5-7B-Instruct"

inference_file="/data3/gwy/Agent-Distillation/AgentGym-main/agenteval/babyai_test.json"

mkdir -p "./result/${base_name}_babyai"
output_file="./result/${base_name}_babyai/${base_name}_babyai_result.jsonl"

chat_template="chatml"
action_format="react"

# environment parameters
task_name="babyai"
max_round="10"
env_server_base="http://127.0.0.1:36001"

python -u base_eval.py \
        --model_path "${model_path}" \
        --inference_file "${inference_file}" \
        --output_file "${output_file}" \
        --task_name "${task_name}" \
        --seed "${seed}" \
        --max_round "${max_round}" \
        --env_server_base "${env_server_base}" \
        --chat_template "${chat_template}" \
        --action_format "${action_format}" \
        --use_vllm
