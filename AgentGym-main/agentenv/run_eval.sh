#!/bin/bash

export VLLM_USE_MODELSCOPE=0
export CUDA_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Default values
temperature=0.4
top_p=0.95

echo "Using temperature: $temperature"
echo "Using top_p: $top_p"

# 定义模型列表
#/data/szs/250010072/public/models/Qwen2.5-3B-Instruct
#/data/szs/share/Qwen2.5-7B-Instruct
#/data/szs/share/gwy/Agent-Distillation/AgentTrajl_Qwen2.5-7B-Instruct_20260210093016/checkpoint-1282
#/data/szs/share/gwy/Agent-Distillation/AgentTrajl_Qwen2.5-3B-Instruct_20260210002848/checkpoint-1282
#"/data/szs/share/gwy/Agent-Distillation/AgentTrajlv2_Qwen2.5-7B-Instruct_20260212235625/checkpoint-978"
#/data/szs/share/gwy/Agent-Distillation/AgentTrajlv2_Qwen2.5-3B-Instruct_20260212235736/checkpoint-978
#/data/szs/share/gwy/Agent-Distillation/AgentTrajlv3_Qwen2.5-3B-Instruct_20260214201524/checkpoint-1282
#/data/szs/share/gwy/Agent-Distillation/AgentTrajlv3_Qwen2.5-7B-Instruct_20260214234512/checkpoint-1282
models=(
    "/data/szs/share/gwy/Agent-Distillation/AgentTrajlv5_Qwen2.5-7B-Instruct_js_action_True_20260313110246/checkpoint-1282"
)
base_models=(
    "SDFT-v5-js-Qwen2.5-7B-Instruct-action-True"
)
models_template=(
    "chatml"
)

#"sciworld" "textcraft" "alfworld" "babyai" "alfworld_state"
# 定义任务列表
tasks=( 
    "sciworld" "textcraft" "alfworld" "babyai" "alfworld_state"
)
tasks_max_round=(
    "alfworld" "30"
    "textcraft" "20"
    "sciworld" "30"
    "babyai" "20"
    "alfworld_state" "30"
)

# 通用配置
seed="42"
action_format="react"
max_round="10"
env_server_base="http://127.0.0.1:36001"
server_port="36001"
project_root="/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main"

# 清理函数
SERVER_PID=""
cleanup() {
    if [ -n "$SERVER_PID" ]; then
        echo "Stopping server (PID: $SERVER_PID)..."
        kill $SERVER_PID 2>/dev/null
        wait $SERVER_PID 2>/dev/null
    fi
}
trap cleanup EXIT INT TERM

# 切换到脚本所在目录 (agentenv)
cd "$(dirname "$0")"

for j in "${!models[@]}"; do
    model_path="${models[$j]}"
    base_name="${base_models[$j]}"
    chat_template="${models_template[$j]}"
    echo "==========================================="
    echo "Evaluating model: $base_name"
    echo "Path: $model_path"
    echo "Chat Template: $chat_template"
    echo "==========================================="

    for task_name in "${tasks[@]}"; do
        echo "-------------------------------------------"
        echo "Starting task: $task_name"

        # 获取任务特定的 max_round
        current_max_round="$max_round"
        for ((i=0; i<${#tasks_max_round[@]}; i+=2)); do
            if [[ "${tasks_max_round[i]}" == "$task_name" ]]; then
                current_max_round="${tasks_max_round[i+1]}"
                break
            fi
        done        
        # 根据任务配置环境
        if [ "$task_name" == "alfworld" ]; then
            env_dir="../agentenv-alfworld"
            server_cmd="nohup alfworld --host 0.0.0.0 --port $server_port > alfworld_server.log 2>&1 &"
            inference_file="$project_root/agenteval/alfworld_test.json"
        elif [ "$task_name" == "alfworld_state" ]; then
            env_dir="../agentenv-alfworld"
            server_cmd="nohup alfworld --host 0.0.0.0 --port $server_port > alfworld_server.log 2>&1 &"
            inference_file="$project_root/agenteval/alfworld_test.json"
        elif [ "$task_name" == "babyai" ]; then
            env_dir="../agentenv-babyai"
            server_cmd="nohup babyai --host 0.0.0.0 --port $server_port > babyai_server.log 2>&1 &"
            inference_file="$project_root/agenteval/babyai_test.json"
        elif [ "$task_name" == "sciworld" ]; then
            env_dir="../agentenv-sciworld"
            server_cmd="nohup sciworld --host 0.0.0.0 --port $server_port > sciworld_server.log 2>&1 &"
            inference_file="$project_root/agenteval/sciworld_test.json"
        elif [ "$task_name" == "textcraft" ]; then
            env_dir="../agentenv-textcraft"
            server_cmd="nohup textcraft --host 0.0.0.0 --port $server_port > textcraft_server.log 2>&1 &"
            inference_file="$project_root/agenteval/textcraft_test.json"
        else
            echo "Unknown task: $task_name"
            continue
        fi
        
        # 启动环境服务器
        echo "Starting server for $task_name..."
        pushd "$env_dir" > /dev/null
        eval "$server_cmd"
        SERVER_PID=$!
        echo "$task_name server started, PID: $SERVER_PID"
        popd > /dev/null
        
        # 等待服务器启动
        sleep 10

        # 准备输出目录
        output_dir="./result/${base_name}"
        mkdir -p "$output_dir"
        output_file="${output_dir}/${base_name}_${task_name}_result.jsonl"

        # 运行评估
        echo "Running evaluation..."
        python -u base_eval.py \
            --model_path "${model_path}" \
            --inference_file "${inference_file}" \
            --output_file "${output_file}" \
            --task_name "${task_name}" \
            --seed "${seed}" \
            --max_round "${current_max_round}" \
            --env_server_base "${env_server_base}" \
            --chat_template "${chat_template}" \
            --action_format "${action_format}" \
            --temperature "${temperature}" \
            --top_p "${top_p}" \
            --use_vllm >> "${base_name}_${task_name}_log.log"
        
        # 停止服务器
        cleanup
        SERVER_PID=""
        sleep 5
    done
done

echo "All evaluations completed."
