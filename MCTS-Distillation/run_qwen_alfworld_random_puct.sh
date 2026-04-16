#!/bin/bash

# Qwen2.5-3B-Instruct + AlfWorld MCTS (本地vLLM推理) + RandomPUCT随机选择策略
# 统一公式版本: 仅4个核心参数 (n_simulations, max_depth, c_puct, temperature)
# 使用本地模型: /data/szs/share/Qwen2.5-3B-Instruct
# 数据文件: /data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v3/alfworld_train.json

# 禁用代理
unset all_proxy
unset ALL_PROXY
unset HTTP_PROXY
unset HTTPS_PROXY
unset http_proxy
unset https_proxy

# ============ 模型配置 ============
MODEL_PATH="/data/szs/share/Qwen2.5-3B-Instruct"
SERVER_PORT=36003

# 数据集配置
DATASET_FILE="/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v3/alfworld_train.json"

# ============ 任务配置 ============
TASK_START=4
TASK_END=5

# ============ MCTS核心参数 (4个) ============
N_SIMULATIONS=50                 # 模拟次数（迭代次数）
MAX_DEPTH=30                     # 最大搜索深度
C_PUCT=1.414                     # UCT探索系数
TEMPERATURE=0.7                  # LLM采样温度（用于生成动作）

# ============ 扩展预算参数 ============
SFT_BRANCH_BUDGET=30.0           # SFT轨迹节点总分支预算（基于熵归一化分配）
BASE_EXPANSION_BUDGET=3          # 非SFT节点基础扩展预算（熵自适应）
SFT_DISTANCE_PENALTY=1         # SFT距离惩罚系数（越远越难被选中，0表示不启用）

# ============ RandomPUCT策略配置 ============
SELECTION_STRATEGY="random_puct"
SELECTION_TEMPERATURE=1.0        # RandomPUCT随机性: 越低越倾向高分，越高越随机

# vLLM配置
GPU_MEMORY_UTILIZATION=0.85
TENSOR_PARALLEL_SIZE=1

# ============ 自动生成标识和路径 ============
MODEL_NAME=$(basename "$MODEL_PATH")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RUN_ID="${MODEL_NAME}_RandomPUCT_T${SELECTION_TEMPERATURE}_${TIMESTAMP}"

OUTPUT_DIR="./mcts_results/${RUN_ID}"
SERVER_LOG="./logs/alfworld_server_${RUN_ID}.log"
MCTS_LOG="./logs/mcts_${RUN_ID}.log"

mkdir -p "$OUTPUT_DIR"
mkdir -p "./logs"

# 清理函数
SERVER_PID=""
cleanup() {
    if [ -n "$SERVER_PID" ]; then
        echo "[*] Stopping server (PID: $SERVER_PID)..."
        kill $SERVER_PID 2>/dev/null
        wait $SERVER_PID 2>/dev/null
    fi
}
trap cleanup EXIT INT TERM

# 检查路径
if [ ! -d "$MODEL_PATH" ]; then
    echo "[-] Error: Model path does not exist: $MODEL_PATH"
    exit 1
fi

if [ ! -f "$DATASET_FILE" ]; then
    echo "[-] Error: Dataset file does not exist: $DATASET_FILE"
    exit 1
fi

echo "========================================"
echo "Qwen2.5-3B-Instruct MCTS AlfWorld"
echo "RandomPUCT Selection Strategy"
echo "统一公式版本 (Unified Formula)"
echo "========================================"
echo "Model: $MODEL_PATH"
echo "Dataset: $DATASET_FILE"
echo "Tasks: $TASK_START ~ $TASK_END"
echo "Timestamp: $TIMESTAMP"
echo ""
echo "MCTS核心参数 (4个):"
echo "  - n_simulations: $N_SIMULATIONS"
echo "  - max_depth: $MAX_DEPTH"
echo "  - c_puct: $C_PUCT"
echo "  - temperature: $TEMPERATURE"
echo ""
echo "扩展预算参数:"
echo "  - sft_branch_budget: $SFT_BRANCH_BUDGET (SFT节点基于熵归一化分配)"
echo "  - base_expansion_budget: $BASE_EXPANSION_BUDGET (非SFT节点熵自适应)"
echo "  - sft_distance_penalty: $SFT_DISTANCE_PENALTY (距SFT越远越难被选中)"
echo ""
echo "选择策略: $SELECTION_STRATEGY"
echo "  - selection_temperature: $SELECTION_TEMPERATURE"
echo ""
echo "SFT Trajectory: ENABLED"
echo "Output Dir: $OUTPUT_DIR"
echo "========================================"
echo ""
echo "统一公式特性说明:"
echo "  ✓ 黄金轨迹价值回传: 深层SFT节点自然获得更高Q值"
echo "  ✓ 熵自适应扩展预算: 高熵节点自动获得更多扩展预算"
echo "  ✓ 移除硬编码阈值: 更平滑的深度衰减(gamma=0.95)"
echo "  ✓ 简化参数配置: 仅需4个核心参数"
echo ""
echo "RandomPUCT策略说明:"
echo "  - 将PUCT分数softmax转换为概率分布"
echo "  - 按概率随机采样选择子节点"
echo "  - selection_temperature控制随机性:"
echo "      低(0.1-0.5): 倾向高分节点"
echo "      中(1.0): 平衡探索与利用"
echo "      高(2.0+): 均匀随机探索"
echo "========================================"

# 启动AlfWorld服务器
echo "[*] Starting AlfWorld server on port $SERVER_PORT..."
nohup alfworld --host 0.0.0.0 --port $SERVER_PORT > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
echo "[+] Server started, PID: $SERVER_PID"

# 等待服务器启动
sleep 10

# 检查服务器是否正常运行
if ! curl -s "http://127.0.0.1:$SERVER_PORT" > /dev/null 2>&1; then
    echo "[-] Warning: Server may not be ready yet, continuing anyway..."
fi

# 运行MCTS数据收集（使用RandomPUCT策略）
echo "[*] Running MCTS with Qwen2.5-3B-Instruct + RandomPUCT..."
echo "[*] Logs will be saved to: $MCTS_LOG"

python run_mcts_llm.py \
    --model_type vllm \
    --model_path $MODEL_PATH \
    --dataset_file $DATASET_FILE \
    --env_server "http://127.0.0.1:$SERVER_PORT" \
    --output_dir "$OUTPUT_DIR" \
    --use_sft \
    --verbose \
    --task_start $TASK_START \
    --task_end $TASK_END \
    --selection_strategy $SELECTION_STRATEGY \
    --n_simulations $N_SIMULATIONS \
    --max_depth $MAX_DEPTH \
    --c_puct $C_PUCT \
    --temperature $TEMPERATURE \
    --selection_temperature $SELECTION_TEMPERATURE \
    --sft_branch_budget $SFT_BRANCH_BUDGET \
    --base_expansion_budget $BASE_EXPANSION_BUDGET \
    --sft_distance_penalty $SFT_DISTANCE_PENALTY \
    2>&1 | tee "$MCTS_LOG"

echo "[+] Done!"
echo "[+] Results saved to: $OUTPUT_DIR"
echo "[+] Server log: $SERVER_LOG"
echo "[+] MCTS log: $MCTS_LOG"
