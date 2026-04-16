# SFT-MCTS 框架详细文档

## 1. 系统概述

SFT-MCTS（Supervised Fine-Tuning Monte Carlo Tree Search）是一个结合专家轨迹初始化与蒙特卡洛树搜索的框架，用于收集高质量的训练数据以进行LLM Agent的蒸馏。

### 1.1 核心思想

- **SFT轨迹初始化**：使用专家成功轨迹初始化搜索树，构建"黄金路径"
- **MCTS探索**：在黄金路径周围进行探索，发现更优或替代路径
- **数据收集**：记录完整的搜索树结构、访问统计、Q值、先验概率等信息
- **可视化**：可视化展示搜索树，黄金路径垂直排列，分支横向展开

### 1.2 系统架构

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           SFT-MCTS Framework                            │
├─────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌──────────┐ │
│  │   Dataset   │───▶│ SFT Extract │───▶│  MCTS Tree  │───▶│   Data   │ │
│  │  (AgentGym) │    │   (Parser)  │    │   Search    │    │ Collect  │ │
│  └─────────────┘    └─────────────┘    └──────┬──────┘    └────┬─────┘ │
│                                                │                │      │
│                                         ┌──────▼──────┐    ┌────▼─────┐│
│                                         │   vLLM      │    │   JSON   ││
│                                         │   Model     │    │  Output  ││
│                                         │(Qwen/DS...) │    │          ││
│                                         └──────┬──────┘    └────┬─────┘│
│                                                │                │      │
│                                         ┌──────▼──────┐    ┌────▼─────┐│
│                                         │  AlfWorld   │    │Visualizer││
│                                         │   Server    │    │  (Web)   ││
│                                         └─────────────┘    └──────────┘│
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 核心组件

### 2.1 MCTSNode（节点）

每个节点代表一个环境状态，包含完整的对话历史和统计信息。

#### 属性表

| 属性 | 类型 | 描述 |
|------|------|------|
| **基本信息** |||
| `state` | `str` | 环境状态（观察） |
| `parent` | `MCTSNode` | 父节点引用 |
| `children` | `Dict[str, MCTSNode]` | 子节点字典，key为动作 |
| `action` | `str` | 到达该节点的动作（解析后） |
| `raw_action` | `str` | LLM生成的原始动作文本 |
| **MCTS统计** |||
| `visit_count` | `int` | 访问次数 N(s,a) |
| `value_sum` | `float` | 价值总和 Q(s,a) |
| `q_value` | `property` | 平均价值 = value_sum / visit_count |
| **LLM信息** |||
| `prior` | `float` | 先验概率 P(s,a) |
| `action_entropy` | `float` | 动作熵值（不确定性） |
| `action_log_prob` | `float` | 动作对数概率 |
| `llm_result` | `Any` | 完整LLM生成结果（含metadata） |
| **对话历史** |||
| `messages` | `List[Dict]` | 到达该节点的完整对话历史 |
| **环境信息** |||
| `reward` | `float` | 即时奖励 |
| `is_terminal` | `bool` | 是否终止状态 |
| **标记** |||
| `is_golden_path` | `bool` | 是否属于SFT黄金轨迹 |
| `is_success` | `bool` | 是否成功终止节点 |
| **统计信息** |||
| `stats` | `NodeStatistics` | 节点统计对象 |

#### NodeStatistics属性

| 属性 | 类型 | 描述 |
|------|------|------|
| `created_at` | `int` | 创建时的模拟次数 |
| `expanded_at` | `int` | 扩展时的模拟次数 |
| `depth` | `int` | 节点深度 |
| `expansion_entropy` | `float` | 扩展时的熵值 |
| `max_prob` | `float` | 扩展时的最大概率 |

### 2.2 搜索配置（SearchConfig）

| 参数 | 默认值 | 描述 |
|------|--------|------|
| `n_simulations` | 50 | MCTS模拟次数（迭代次数） |
| `max_depth` | 30 | 最大搜索深度 |
| `gamma` | 0.99 | 折扣因子 |
| `c_puct` | 1.414 | UCT探索系数（√2） |
| `use_puct` | False | 是否使用PUCT策略 |
| `n_actions_per_expansion` | 5 | 每次扩展生成的动作数 |
| `temperature` | 0.7 | LLM采样温度 |
| `top_p` | 0.9 | Nucleus采样参数 |
| `max_tokens` | 500 | LLM生成最大token数 |

---

## 3. MCTS流程详解

### 3.1 标准MCTS vs LLM-MCTS

| 阶段 | 标准MCTS | LLM-MCTS（本框架） |
|------|----------|-------------------|
| **Selection** | 相同：使用UCT/PUCT选择 | 使用UCT/PUCT选择 |
| **Expansion** | 随机生成子节点 | LLM生成多个候选动作 |
| **Simulation** | 随机 rollout | **LLM评估状态价值** |
| **Backup** | 回溯更新统计 | 相同：回溯更新统计 |

### 3.2 完整搜索流程

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         search() 主流程                                   │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 1. 初始化根节点                                                           │
│    - 使用 initial_messages（SFT数据集或环境默认）                          │
│    - root.stats.depth = 0                                                │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 2. 构建SFT初始树（可选）                                                    │
│    IF sft_trajectory provided:                                           │
│        CALL _build_tree_from_sft()                                       │
│        - 遍历SFT轨迹，逐个执行动作                                          │
│        - 使用compute_logprob计算概率统计                                    │
│        - 标记所有节点 is_golden_path=True                                  │
│        - 最后一个节点标记 is_success=True, is_terminal=True                │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 3. MCTS迭代（n_simulations次）                                             │
│    FOR i IN range(n_simulations):                                         │
│        ├─► Selection:  _select(root) → leaf_node                         │
│        ├─► Expansion:  _expand(leaf_node) → 生成新子节点                  │
│        ├─► Evaluation: _evaluate(eval_node) → value                      │
│        └─► Backup:     _backup(eval_node, value) → 更新路径统计          │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ 4. 返回搜索树                                                             │
│    RETURN root                                                           │
└──────────────────────────────────────────────────────────────────────────┘
```

### 3.3 选择阶段（Selection）

```python
def _select(self, node: MCTSNode) -> MCTSNode:
    """
    从根节点遍历到叶子节点
    使用选择策略（UCT/PUCT）选择最优子节点
    """
    current = node
    depth = 0

    while not current.is_leaf and not current.is_terminal and depth < max_depth:
        action, child = selection_strategy.select(current)
        current = child
        depth += 1

    return current  # 返回叶子节点或终止节点
```

**选择策略实现：**

| 策略 | 公式 | 特点 |
|------|------|------|
| **UCT** | Q + c·√(2·ln(N_parent)/N_node) | 平衡探索与利用，理论最优 |
| **PUCT** | Q + c·P·√(N_parent)/(1+N_node) | 结合先验概率，适合LLM场景 |
| **Greedy** | Q | 只利用，无探索 |
| **EpsilonGreedy** | (1-ε)·best + ε·random | 以ε概率随机探索 |

### 3.4 扩展阶段（Expansion）

```python
def _expand(self, node: MCTSNode, iter_idx: int):
    """
    使用LLM生成候选动作扩展节点
    自适应宽度：只生成缺少的子节点数
    """
    # 终止节点不扩展
    if node.is_terminal:
        return

    # 计算需要生成的新动作数
    existing = len(node.children)
    n_needed = config.n_actions_per_expansion - existing

    if n_needed <= 0:
        return  # 已有足够子节点

    # 使用LLM生成n_needed个候选回复
    results = llm_model.generate_multiple(
        messages=node.messages,
        n=n_needed,
        temperature=config.temperature,
        top_p=config.top_p
    )

    # 解析动作并创建子节点
    for result in results:
        action = env.parse_action(result.text)

        # 克隆环境执行动作
        cloned_env = env.clone()
        obs, reward, done, info = cloned_env.step(action)

        # 创建子节点
        child = node.add_child(
            action=action,
            raw_action=result.text,
            state=obs,
            prior=compute_prior(result),
            entropy=result.metadata.get("entropy", 0),
            log_prob=result.log_prob,
            messages=node.messages + [assistant_msg, user_msg]
        )
        child.is_terminal = done
        child.reward = reward
```

**扩展特性：**

1. **自适应宽度**：根据已有子节点数动态调整生成数量
2. **即时状态填充**：子节点创建时立即执行动作获取真实状态
3. **概率统计**：使用compute_logprob计算先验、熵、对数概率
4. **终止检查**：终止节点不会被扩展

### 3.5 评估阶段（Evaluation）

```python
def _evaluate(self, node: MCTSNode) -> float:
    """
    评估节点价值
    - 终止节点：返回实际奖励
    - 非终止节点：返回0（简化的价值估计）
    """
    if node.is_terminal:
        return node.reward
    return 0.0
```

**与传统MCTS的区别：**
- 传统MCTS：使用随机rollout直到终止
- LLM-MCTS：直接返回终止节点的实际奖励（或0）
- 原因：LLM生成成本高，且环境交互已经发生在扩展阶段

### 3.6 回溯阶段（Backup）

```python
def _backup(self, node: MCTSNode, value: float):
    """
    从叶子节点回溯到根节点，更新路径上的统计信息
    """
    current = node
    discount = 1.0

    while current is not None:
        current.visit_count += 1
        current.value_sum += discount * value

        # 加入即时奖励，应用折扣
        value = current.reward + config.gamma * value
        discount *= config.gamma

        current = current.parent
```

**更新规则：**
- 访问计数：每个节点访问次数+1
- 价值累加：累加折扣后的价值
- 即时奖励：加入当前节点的即时奖励
- 折扣传播：随着深度增加，折扣因子累积

---

## 4. SFT轨迹初始化

### 4.1 数据格式

AgentGym SFT数据格式：

```json
{
    "item_id": "look_at_obj_in_light-AlarmClock-None-DeskLamp-301_trial_T20190907_174127_043461",
    "conversations": [
        {"from": "human", "value": "系统提示词...", "loss": null},
        {"from": "gpt", "value": "OK. I'll follow...", "loss": false},
        {"from": "human", "value": "初始观察...", "loss": null},
        {"from": "gpt", "value": "Thought: ...\nAction: ...", "loss": true},
        {"from": "human", "value": "环境反馈...", "loss": null},
        {"from": "gpt", "value": "Thought: ...\nAction: ...", "loss": true},
        ...
    ]
}
```

### 4.2 提取逻辑

```python
def extract_sft_trajectory(item: dict) -> Tuple[List[Dict], List[Tuple[str, str]]]:
    """
    提取SFT轨迹

    Returns:
        initial_messages: [系统提示, OK, 初始观察]
        trajectory: [(next_observation, full_action), ...]
    """
    conversations = item["conversations"]

    # 前3条作为初始messages
    initial_messages = [
        {"role": "user", "content": conversations[0]["value"]},
        {"role": "assistant", "content": conversations[1]["value"]},
        {"role": "user", "content": conversations[2]["value"]},
    ]

    # 从第3条开始，每隔2条是一个obs-action pair
    trajectory = []
    i = 3
    while i < len(conversations):
        if conversations[i]["from"] == "gpt":
            action = conversations[i]["value"]
            if i + 1 < len(conversations) and conversations[i+1]["from"] == "human":
                obs = conversations[i+1]["value"]
                trajectory.append((obs, action))
        i += 2

    return initial_messages, trajectory
```

### 4.3 SFT树构建流程

```
┌────────────────────────────────────────────────────────────────┐
│              _build_tree_from_sft()                            │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 初始化                                                      │
│ - current = root                                            │
│ - messages = initial_messages.copy()                        │
│ - root.is_golden_path = True                                │
│ - golden_path_nodes = [root]                                │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 遍历SFT轨迹（for i, (next_obs, full_action) in enumerate）   │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 1. 解析动作                                                    │
│    parsed_action = env.parse_action(full_action)              │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 2. 计算概率统计（使用compute_logprob）                          │
│    log_prob, entropy, prior, metadata =                       │
│        _compute_sft_action_stats(messages, full_action, i)    │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 3. 执行动作获取真实状态                                         │
│    obs, reward, done, info = cloned_env.step(parsed_action)   │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 4. 创建子节点                                                  │
│    child = current.add_child(...)                             │
│    child.is_terminal = done                                   │
│    child.is_golden_path = True  ← 标记黄金轨迹                 │
│    child.is_success = done      ← 最后节点标记成功             │
│    child.reward = reward                                      │
└────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────────────┐
│ 5. 如果done=True，终止构建                                      │
│    break                                                      │
└────────────────────────────────────────────────────────────────┘
```

### 4.4 概率计算（compute_logprob）

```python
def _compute_sft_action_stats(self, messages, action, step_idx):
    """
    使用LLM模型计算给定SFT动作的概率统计
    不重新生成，直接计算概率
    """
    result = self.llm_model.compute_logprob(
        messages=messages,
        response=action,
    )

    log_prob = result["log_prob"]      # 对数概率
    entropy = result["entropy"]        # 熵
    prior = result["length_normalized_prior"]  # 长度正则化先验

    return log_prob, entropy, prior, result
```

---

## 5. 可视化设计

### 5.1 布局策略

**目标**：黄金轨迹垂直排列（从上到下），其他分支横向展开

```
        Level 0          Level 1          Level 2          Level 3
           │                │                │                │
           ▼                ▼                ▼                ▼

    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
    │     #0      │  │     #1      │  │     #2      │  │     #3      │
    │   (Root)    │──│  Golden     │──│  Golden     │──│  Golden     │
    │ is_golden✓  │  │ is_golden✓  │  │ is_golden✓  │  │ is_success✓ │
    └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └─────────────┘
           │                │                │
           │           ┌────┴────┐           │
           │           ▼         ▼           │
           │      ┌────────┐ ┌────────┐      │
           │      │  #4    │ │  #5    │      │
           │      │ Branch │ │ Branch │      │
           │      └────────┘ └────────┘      │
           │                                 │
      ┌────┴────┐                        ┌───┴───┐
      ▼         ▼                        ▼       ▼
  ┌────────┐ ┌────────┐            ┌────────┐ ┌────────┐
  │  #6    │ │  #7    │            │  #8    │ │  #9    │
  │ Branch │ │ Branch │            │ Branch │ │ Branch │
  └────────┘ └────────┘            └────────┘ └────────┘
```

### 5.2 层级计算算法

```javascript
function calculateLevel(nodeId) {
    if (node.is_golden_path) {
        // 黄金轨迹节点：层级 = 深度（垂直排列）
        return node.depth;
    }

    // 非黄金轨迹节点：递归计算相对于黄金轨迹的偏移
    parentId = getParentId(nodeId);
    if (parent is golden) {
        return parent.level + 1;  // 从黄金轨迹横向展开
    }
    return calculateLevel(parentId) + 1;
}
```

### 5.3 节点样式

| 类型 | 背景色 | 边框色 | 边框宽度 | 阴影 |
|------|--------|--------|----------|------|
| **黄金轨迹** | 金色(#fbbf24) | 深金色(#d97706) | 3px | 金色阴影 |
| **成功终止** | 渐变 | 绿色(#22c55e) | 3px | 绿色阴影 |
| **普通节点** | 渐变（基于Q值/访问数） | 深蓝(#1e293b) | 1px | 默认阴影 |

### 5.4 交互功能

- **点击节点**：显示详细信息（ID、访问数、Q值、UCB、深度、Thought、Action等）
- **深度滑块**：控制显示的最大深度
- **迭代滑块**：控制显示的迭代步数（动画播放）
- **颜色选项**：按访问数或Q值着色

---

## 6. 数据收集与输出

### 6.1 收集字段

```python
def collect_mcts_tree_data(root, task_id, task_idx, golden_path_ids):
    node_data = {
        "node_id": str,              # 节点ID（如 "0", "0_1", "0_1_2"）
        "action": str,               # 解析后的动作
        "raw_action": str,           # 原始LLM输出
        "state": str,                # 状态（截断500字符）
        "observation": str,          # 完整观察
        "available_actions": List[str],  # 可用动作列表
        "visit_count": int,          # 访问次数
        "value_sum": float,          # 价值总和
        "q_value": float,            # 平均价值
        "prior": float,              # 先验概率
        "reward": float,             # 即时奖励
        "is_terminal": bool,         # 是否终止
        "is_golden_path": bool,      # 是否黄金轨迹
        "is_success": bool,          # 是否成功
        "depth": int,                # 节点深度
        "created_at": int,           # 创建迭代
        "entropy": float,            # 熵值
        "log_prob": float,           # 对数概率
        "messages": List[Dict],      # 完整对话历史
        "children": List[Dict],      # 子节点列表
    }
```

### 6.2 输出JSON结构

```json
{
    "task_idx": 0,
    "task_id": "look_at_obj_in_light-AlarmClock-None-DeskLamp-301_trial_T20190907_174127_043461",
    "root_visits": 50,
    "tree_size": 120,
    "tree_depth": 5,
    "golden_path_ids": ["0", "0_0", "0_0_0", "0_0_0_0"],
    "search_time": 45.2,
    "search_stats": {
        "n_simulations": 50,
        "n_actions_per_expansion": 5,
        "c_puct": 1.414,
        "use_puct": false,
        "temperature": 0.7,
        "selection_strategy": "UCTSelection"
    },
    "top_actions": [
        {"action": "take alarmclock 1", "visits": 25, "q_value": 0.85, "prior": 0.3},
        ...
    ],
    "nodes": [...]
}
```

### 6.3 文件命名

```
mcts_results/
├── task_0000_mcts.json
├── task_0001_mcts.json
├── task_0002_mcts.json
└── ...
```

---

## 7. 使用流程

### 7.1 启动环境服务器

```bash
# AlfWorld环境服务器
python alfworld_server.py --host 127.0.0.1 --port 36003
```

### 7.2 运行SFT-MCTS搜索

```bash
python run_mcts_llm.py \
    --model_type vllm \
    --model_path "/path/to/Qwen2.5-3B-Instruct" \
    --task_start 0 \
    --task_end 10 \
    --n_simulations 50 \
    --n_actions 5 \
    --use_sft \
    --dataset_file "/path/to/alfworld_train.json" \
    --output_dir "./mcts_results" \
    --verbose
```

### 7.3 启动可视化

```bash
python mcts_visualizer.py
# 访问 http://localhost:8509
```

---

## 8. 关键设计决策

### 8.1 为什么选择扩展时执行动作？

**标准MCTS**：扩展时创建占位节点，模拟阶段执行随机动作
**本框架**：扩展时立即执行动作并填充状态

**原因**：
1. LLM生成成本高，不能浪费在随机rollout上
2. 环境交互代价高（需要调用AlfWorld服务器）
3. 需要真实状态来进行LLM价值评估

### 8.2 为什么简化评估阶段？

**传统MCTS**：从节点开始随机模拟直到终止
**本框架**：直接返回终止节点的奖励（或0）

**原因**：
1. LLM-based rollout成本高且不可靠
2. 扩展阶段已经收集了真实奖励
3. 终止节点的奖励是任务的最终反馈

### 8.3 为什么使用compute_logprob而不是重新生成？

**原因**：
1. **准确性**：计算给定response的概率比采样更准确
2. **效率**：不需要重新生成，节省计算资源
3. **一致性**：确保SFT轨迹的概率统计基于相同模型

---

## 9. 扩展性

### 9.1 添加新选择策略

继承 `SelectionStrategy` 基类：

```python
class MySelectionStrategy(SelectionStrategy):
    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        # 实现选择逻辑
        pass

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        # 实现评分逻辑
        pass
```

### 9.2 添加新环境

继承 `BaseEnvWrapper` 基类：

```python
class MyEnvWrapper(BaseEnvWrapper):
    CONVERSATION_START = [...]

    def initialize(self) -> bool:
        pass

    def reset(self, task_id: str) -> str:
        pass

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        pass

    def parse_action(self, text: str) -> str:
        pass
```

---

## 10. 调试与监控

### 10.1 日志输出

设置 `verbose=True` 查看：
- SFT轨迹构建过程
- 每个MCTS迭代的进度
- 扩展统计（生成数、新子节点数）
- 搜索摘要（树大小、深度、Top Actions）

### 10.2 常见问题

| 问题 | 原因 | 解决 |
|------|------|------|
| 环境连接失败 | AlfWorld服务器未启动 | 检查端口36003 |
| OOM | 模型太大 | 减少batch size或使用更小模型 |
| 扩展失败 | 动作解析错误 | 检查parse_action实现 |
| 黄金路径不显示 | golden_path_ids为空 | 确保use_sft=True且数据集正确 |

---

## 11. 总结

SFT-MCTS框架结合了专家知识的引导（SFT初始化）和系统性探索（MCTS），通过以下方式收集高质量训练数据：

1. **专家引导**：使用成功轨迹初始化，确保基础质量
2. **概率统计**：计算每个SFT动作的熵、先验、对数概率
3. **系统探索**：在专家路径周围进行受控探索
4. **完整记录**：保存搜索树结构、统计信息、对话历史
5. **可视化**：直观展示搜索过程和结果

这些数据可用于后续的RL训练、模仿学习或知识蒸馏。
