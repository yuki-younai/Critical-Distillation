# ExpDistillation - LLM-based MCTS

基于大语言模型的蒙特卡洛树搜索（MCTS）框架，用于AlfWorld环境中的任务规划和学习。

**注意**: 当前版本直接使用 `LLMMCTSSearcher` 进行MCTS模拟，移除了Agent层封装。

## 主要特性

1. **MCTS数据收集**: 执行一次完整的MCTS搜索，收集完整搜索树数据用于蒸馏
2. **LLM驱动的MCTS**: 使用LLM生成候选动作和评估状态价值
3. **多种模型支持**: 支持vLLM本地推理、OpenAI API
4. **标准MCTS策略**: 实现标准UCT和结合LLM先验的PUCT选择策略
5. **概率和熵记录**: 记录LLM生成每个动作的概率分布和熵值

## 项目结构

```
ExpDistillation/
├── mcts_llm/                    # LLM-based MCTS实现
│   ├── __init__.py
│   ├── models/                  # 模型接口层
│   │   ├── __init__.py
│   │   ├── base.py             # 基类接口
│   │   ├── vllm_model.py       # vLLM实现
│   │   └── api_model.py        # API模型实现
│   ├── core/                    # MCTS核心
│   │   ├── __init__.py
│   │   ├── node.py             # 树节点（含概率、熵）
│   │   ├── strategies.py       # UCT/PUCT策略
│   │   └── searcher.py         # MCTS搜索器
│   ├── env/                     # 环境封装
│   │   ├── __init__.py
│   │   ├── base_env.py         # 基类
│   │   └── alfworld_env.py     # AlfWorld环境
│   └── README.md               # 详细文档
├── run_mcts_llm.py             # 主入口脚本
├── run_deepseek_alfworld.sh    # DeepSeek运行脚本
├── start_server.sh             # 启动AlfWorld服务器
├── test/                       # 测试脚本目录（18个测试文件）
│   ├── test_mcts_flow.py       # MCTS流程测试
│   ├── test_sft_extraction.py  # SFT数据提取测试
│   ├── test_compute_logprob.py # logprob计算测试
│   ├── test_env_clone.py       # 环境克隆测试
│   ├── test_global_selection.py # 全局选择策略测试
│   └── ...                     # 其他测试和分析工具
│
├── docs/                       # 技术文档目录（19个文档）
│   ├── MCTS_FRAMEWORK.md       # 框架设计文档
│   ├── MCTS_DEBUG_GUIDE.md     # 调试指南
│   ├── SFT_MCTS_FRAMEWORK.md   # SFT-MCTS详细文档
│   └── ...                     # 修复记录和分析文档
│
└── PROJECT_INDEX.md            # 📋 项目文件索引（快速导航）
```

## 快速开始

### 1. 环境准备

启动AlfWorld服务器：
```bash
./start_server.sh
```

或手动启动：
```bash
cd /data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agentenv-alfworld
python server.py --port 36003
```

### 2. 运行MCTS数据收集

**注意**: 本工具执行一次完整的MCTS搜索来收集搜索树数据，而不是用MCTS来执行任务。

#### 使用DeepSeek API (推荐)
```bash
./run_deepseek_alfworld.sh
```

#### 使用OpenAI API
```bash
export OPENROUTER_API_KEY="your-api-key"

python run_mcts_llm.py \
    --model_type openai \
    --model_name gpt-4 \
    --task_start 0 \
    --task_end 10 \
    --n_simulations 50 \
    --n_actions 5 \
    --verbose
```

#### vLLM本地模型
```bash
python run_mcts_llm.py \
    --model_type vllm \
    --model_path /path/to/your/model \
    --task_start 0 \
    --task_end 10 \
    --n_simulations 50 \
    --n_actions 5 \
    --verbose
```

### 3. 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_type` | 模型类型: vllm/openai | required |
| `--model_name` | API模型名称 | deepseek/deepseek-v3.2-exp |
| `--model_path` | vLLM模型路径 | None |
| `--task_start` | 任务起始索引 | 0 |
| `--task_end` | 任务结束索引 | 1 |
| `--n_simulations` | MCTS总模拟次数 | 50 |
| `--n_actions` | 每次扩展生成的动作数 | 5 |
| `--c_puct` | UCT/PUCT探索系数 | 1.414 |
| `--use_puct` | 使用PUCT策略 | False |
| `--max_depth` | MCTS最大搜索深度 | 30 |
| `--temperature` | LLM采样温度 | 0.7 |
| `--verbose` | 详细输出 | False |

## 核心流程

### MCTS数据收集流程

```
对于每个任务:
    1. 重置环境获取初始观察
    2. 创建 LLMMCTSSearcher
    3. 执行一次完整的 search():
       - 执行 n_simulations 次迭代
       - 每次迭代: Selection -> Expansion -> Evaluation -> Backup
    4. 收集搜索树的所有节点数据
    5. 保存树结构和统计信息
```

**注意**: max_depth 用于控制MCTS搜索深度（判断终止），而不是执行步数。

### LLM-based MCTS vs 标准MCTS

```
标准MCTS:   Selection → Expansion → Simulation → Backup

LLM-based:  Selection → Expansion → Evaluation → Backup
                     ↑                  ↑
                 使用LLM生成动作    启发式评估
```

## 核心组件

### 1. 模型接口 (models/)

```python
from mcts_llm import VLLMModel, APILLMModel

# vLLM模型
model = VLLMModel(
    model_name_or_path="/path/to/model",
    gpu_memory_utilization=0.8,
)
model.initialize()

# API模型
model = APILLMModel(
    model_name_or_path="deepseek/deepseek-v3.2-exp",
    api_type="openai",
    api_key="your-api-key",
    api_base="https://openrouter.ai/api/v1",
)
model.initialize()
```

### 2. MCTS搜索器 (core/searcher.py)

```python
from mcts_llm import LLMMCTSSearcher, SearchConfig

# 配置MCTS
search_config = SearchConfig(
    n_simulations=10,           # 每步模拟次数
    n_actions_per_expansion=3,  # 每次扩展动作数
    c_puct=1.414,              # UCT系数
    use_puct=False,            # 是否使用PUCT
    temperature=0.7,           # LLM温度
)

# 创建搜索器
searcher = LLMMCTSSearcher(
    env=env,
    llm_model=model,
    config=search_config,
    verbose=True
)

# 执行MCTS搜索
# 注意：initial_obs 已包含任务描述和可用动作（由 env.observe() 返回，与 AgentGym 一致）
root = searcher.search(initial_obs=obs)

print(f"树大小: {root.tree_size()}")
print(f"树深度: {root.tree_depth()}")
```

### 3. 环境接口 (env/)

```python
from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig

env = AlfWorldEnvWrapper(AlfWorldConfig(
    env_server_base="http://127.0.0.1:36003"
))
env.initialize()

# 重置环境（obs 已包含任务描述和可用动作，与 AgentGym 一致）
obs = env.reset("0")  # 任务索引

# 执行动作
next_obs, reward, done, info = env.step("go to countertop 1")
```

## 完整示例

```python
from mcts_llm import (
    VLLMModel,
    LLMMCTSSearcher,
    SearchConfig,
    AlfWorldEnvWrapper,
    AlfWorldConfig,
)
import json

# 1. 创建模型
model = VLLMModel(model_name_or_path="/path/to/model")
model.initialize()

# 2. 创建环境
env = AlfWorldEnvWrapper(AlfWorldConfig())
env.initialize()

# 3. 配置MCTS
search_config = SearchConfig(
    n_simulations=50,      # 总模拟次数
    n_actions_per_expansion=5,
    max_depth=30,          # 搜索深度限制
    c_puct=1.414,
    use_puct=False,
)

# 4. 执行一次MCTS搜索并收集数据
# 注意：obs 已包含任务描述和可用动作（与 AgentGym 一致）
obs = env.reset("0")

searcher = LLMMCTSSearcher(env, model, search_config)
root = searcher.search(initial_obs=obs)

# 5. 收集树数据
def collect_tree_data(node, node_id="0"):
    data = {
        "node_id": node_id,
        "action": node.action,
        "visit_count": node.visit_count,
        "q_value": node.q_value,
        "prior": node.prior,
        "children": []
    }
    for i, (action, child) in enumerate(node.children.items()):
        data["children"].append(collect_tree_data(child, f"{node_id}_{i}"))
    return data

tree_data = collect_tree_data(root)

# 保存结果
with open("mcts_tree.json", "w") as f:
    json.dump(tree_data, f, indent=2)

print(f"Tree size: {root.tree_size()}")

# 6. 清理
model.close()
env.close()
```

## 输出结果

```json
{
  "task_idx": 0,
  "task_id": "pick_cool_then_place_in_recep-Apple-None-SinkBasin-11_trial_...",
  "search_time": 45.32,
  "tree_size": 156,
  "tree_depth": 8,
  "root_visits": 50,
  "best_action": "go to countertop 1",
  "nodes": [
    {
      "node_id": "0",
      "action": null,
      "visit_count": 50,
      "value_sum": 42.5,
      "q_value": 0.85,
      "prior": 1.0,
      "depth": 0,
      "children": [{"action": "go to countertop 1", "child_id": "0_0"}, ...]
    },
    ...
  ],
  "top_actions": [
    {"action": "go to countertop 1", "visits": 35, "q_value": 0.88, "prior": 0.35},
    {"action": "go to drawer 1", "visits": 10, "q_value": 0.72, "prior": 0.25},
    ...
  ],
  "search_config": {
    "n_simulations": 50,
    "n_actions_per_expansion": 5,
    "c_puct": 1.414,
    "use_puct": false
  }
}
```

## UCT vs PUCT

### UCT (Upper Confidence Bound for Trees)
```
UCT(s, a) = Q(s, a) + c * sqrt(2 * ln(N(s)) / N(s, a))
```
- 不依赖先验知识
- 纯探索-利用平衡

### PUCT (Predictor + UCT)
```
PUCT(s, a) = Q(s, a) + c * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
```
- 结合LLM提供的先验概率 P(s,a)
- 初期更依赖先验，后期更依赖经验

## 测试

### 快速测试

```bash
# 1. MCTS流程测试 (使用Mock模型，无需外部依赖)
python test/test_mcts_flow.py

# 2. SFT数据提取测试
python test/test_sft_extraction.py

# 3. 使用DeepSeek API测试 (需要API key)
python test/run_simple_test.py
```

### 所有测试脚本

| 测试脚本 | 用途 |
|----------|------|
| `test/test_mcts_flow.py` | MCTS完整流程测试（Mock模型） |
| `test/test_sft_extraction.py` | SFT数据格式提取测试 |
| `test/test_compute_logprob.py` | logprob计算测试（vLLM） |
| `test/test_env_clone.py` | 环境克隆测试 |
| `test/test_global_selection.py` | 全局选择策略测试 |
| `test/diagnose_mcts.py` | 诊断MCTS结果 |
| `test/verify_sampled_trajectories.py` | 验证采样轨迹 |

更多测试脚本详见 [PROJECT_INDEX.md](PROJECT_INDEX.md#测试脚本索引-test)

## 参考资料

- **AlphaZero**: Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm
- **UCT**: Bandit based Monte-Carlo Planning (Kocsis & Szepesvári, 2006)
- **PUCT**: Upper Confidence Trees with Prior Knowledge

---

## 项目索引

- **[PROJECT_INDEX.md](PROJECT_INDEX.md)** - 完整的项目文件索引和快速导航
- **[SFT_MCTS_FRAMEWORK.md](SFT_MCTS_FRAMEWORK.md)** - SFT-MCTS框架详细文档
- **[docs/](docs/)** - 技术文档目录（修复记录、调试指南、设计文档）
- **[test/](test/)** - 测试脚本目录（18个测试和分析工具）
