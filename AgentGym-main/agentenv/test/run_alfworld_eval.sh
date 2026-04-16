export VLLM_USE_MODELSCOPE=0
export CUDA_VISIBLE_DEVICES=2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn


cd ..
cd agentenv-alfworld
nohup alfworld --host 0.0.0.0 --port 36001 > alfworld_server.log 2>&1 &
ALFWORLD_PID=$!
echo "Alfworld 已启动，PID: $ALFWORLD_PID"
sleep 10
cd ..
cd agentenv

cleanup() {
    if [ -n "$ALFWORLD_PID" ]; then
        echo "正在关闭 Alfworld (PID: $ALFWORLD_PID)..."
        kill $ALFWORLD_PID
    fi
}
trap cleanup EXIT

seed="42"

#/data/public/model/Qwen2.5-7B-Instruct
#/data3/public/model/Qwen2.5-3B-Instruct
#/data3/public/model/Qwen2.5-14B-Instruct
model_path="/data3/public/model/Qwen2.5-3B-Instruct"
base_name="Qwen2.5-3B-Instruct"

inference_file="/data3/gwy/Agent-Distillation/AgentGym-main/agenteval/alfworld_test.json"

mkdir -p "./result/${base_name}_alfworld"
output_file="./result/${base_name}_alfworld/${base_name}_alfworld_result.jsonl"

chat_template="chatml"
action_format="react"

# environment parameters
task_name="alfworld"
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
