# LLM-based MCTS for AlfWorld

基于大语言模型的蒙特卡洛树搜索框架，用于AlfWorld环境中的任务规划。

## 主要特性

1. **LLM驱动的MCTS**: 使用LLM生成候选动作，替代传统的随机模拟
2. **模型与解析分离**: 模型只生成字符串，动作解析由环境负责
3. **多种模型支持**: 支持vLLM本地推理、OpenAI API、Anthropic API
4. **标准MCTS策略**: 实现标准UCT和结合LLM先验的PUCT选择策略
5. **messages格式保存**: 每个节点保存完整的messages格式对话历史
6. **两种采样模式**:
   - `from_scratch`: 从0开始进行MCTS探索
   - `from_sft`: 在SFT轨迹基础上进行MCTS优化

## 项目结构

```
mcts_llm/
├── __init__.py
├── models/              # 模型接口层
│   ├── base.py         # BaseLLMModel + LLMGenerationResult
│   ├── vllm_model.py   # VLLMModel实现
│   └── api_model.py    # API模型实现
├── core/               # MCTS核心
│   ├── node.py         # MCTSNode（含messages对话历史）
│   ├── strategies.py   # UCTSelection + PUCTSelection
│   └── searcher.py     # LLMMCTSSearcher
├── agent/              # Agent层
│   └── llm_agent.py    # LLMMCTSAgent
├── env/                # 环境封装
│   ├── base_env.py     # 基类（含系统提示词）
│   └── alfworld_env.py # AlfWorld环境（REACT格式）
├── config.yaml         # 配置文件
└── README.md           # 本文档
```

## 核心设计

### 1. 模型与动作解析分离

**模型只负责生成字符串**:
```python
class BaseLLMModel(ABC):
    @abstractmethod
    def generate(self, messages: List[Dict[str, str]], ...) -> LLMGenerationResult:
        """返回生成的原始文本字符串"""
        pass
```

**环境负责解析动作**:
```python
class BaseEnvWrapper(ABC):
    @abstractmethod
    def parse_action(self, text: str) -> str:
        """将LLM生成的文本解析为可执行动作"""
        pass
```

### 2. 系统提示词

AlfWorld环境使用AgentGym的REACT格式系统提示词:

```python
CONVERSATION_START = [
    {
        "role": "system",
        "content": "Interact with a household to solve a task. Imagine you are an intelligent agent..."
    },
    {
        "role": "assistant",
        "content": "OK. I'll follow your instructions and try my best to solve the task."
    },
]
```

### 3. 节点保存messages

每个MCTS节点保存到达该节点时的完整messages对话历史:

```python
@dataclass
class MCTSNode:
    state: Optional[str] = None
    action: Optional[str] = None        # 解析后的动作
    raw_action: Optional[str] = None    # LLM生成的原始文本
    messages: List[Dict[str, str]] = field(default_factory=list)  # 完整对话历史
    ...
```

### 4. 输出数据格式

每个任务保存为JSON文件，包含完整的MCTS树:

```json
{
  "task_idx": 0,
  "task_id": "pick_cool_then_place_in_recep-...",
  "mode": "from_scratch",
  "success": true,
  "total_reward": 1.0,
  "steps": 12,
  "trajectory": [...],
  "tree_stats": {...},
  "mcts_config": {...},
  "mcts_tree": [
    {
      "action": null,
      "raw_action": null,
      "state": "You are in the middle of a room...",
      "visit_count": 20,
      "q_value": 0.85,
      "prior": 1.0,
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": "Task: ...\n\nYou are..."}
      ],
      "children_actions": ["go to countertop 1", "look", ...],
      ...
    },
    {
      "action": "go to countertop 1",
      "raw_action": "Action: go to countertop 1",
      ...
    },
    ...
  ]
}
```

## 快速开始

### 1. 环境准备

启动AlfWorld服务器：
```bash
cd /data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agentenv-alfworld
python server.py --port 36003
```

### 2. 运行MCTS采样

#### vLLM模型 - 从0开始采样
```bash
cd /data/szs/250010072/gwy/Agent-Distillation/ExpDistillation

python run_mcts_llm.py \
    --model_type vllm \
    --model_path /path/to/your/model \
    --mode from_scratch \
    --task_idx 0 \
    --n_simulations 20 \
    --n_actions 5 \
    --verbose
```

#### OpenAI API - 从SFT轨迹采样
```bash
export OPENAI_API_KEY="your-api-key"

python run_mcts_llm.py \
    --model_type openai \
    --model_name gpt-4 \
    --mode from_sft \
    --task_idx 0 \
    --n_simulations 50 \
    --use_puct \
    --verbose
```

## MCTS流程

```
Selection → Expansion → Evaluation → Backup
```

**Expansion详细流程**:
1. 获取当前节点的messages作为LLM输入
2. LLM生成多个候选回复（字符串）
3. 环境解析每个回复为可执行动作
4. 创建子节点，保存：
   - 解析后的action
   - LLM生成的raw_action
   - 完整的messages对话历史
   - 概率、熵等元信息

## UCT vs PUCT

### UCT (Upper Confidence Bound for Trees)
```
UCT(s, a) = Q(s, a) + c * sqrt(2 * ln(N(s)) / N(s, a))
```

### PUCT (Predictor + UCT)
```
PUCT(s, a) = Q(s, a) + c * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
```

## 使用示例

```python
from mcts_llm import (
    VLLMModel, AlfWorldEnvWrapper, LLMMCTSAgent, AgentConfig
)

# 1. 创建模型
model = VLLMModel(model_name_or_path="/path/to/model")
model.initialize()

# 2. 创建环境（包含系统提示词）
env = AlfWorldEnvWrapper(AlfWorldConfig())
env.initialize()

# 3. 创建Agent
agent = LLMMCTSAgent(env, model, AgentConfig(mode="from_scratch"))

# 4. 运行
result = agent.run_episode(task_id="0", task_description="...")

# 5. 获取MCTS树（包含所有节点的messages）
root = agent.searcher.root
for node in root.get_all_nodes():
    print(f"Action: {node.action}")
    print(f"Messages: {node.messages}")
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--model_type` | 模型类型: vllm/openai/anthropic | required |
| `--model_path` | 模型路径或名称 | required |
| `--mode` | 采样模式 | required |
| `--n_simulations` | MCTS模拟次数 | 20 |
| `--n_actions` | 每次扩展生成的动作数 | 5 |
| `--c_puct` | UCT/PUCT探索系数 | 1.414 |
| `--use_puct` | 使用PUCT策略 | False |
| `--temperature` | LLM采样温度 | 0.7 |

## 参考资料

- AgentGym: https://github.com/THUDM/AgentGym
- UCT: Bandit based Monte-Carlo Planning (Kocsis & Szepesvári, 2006)
