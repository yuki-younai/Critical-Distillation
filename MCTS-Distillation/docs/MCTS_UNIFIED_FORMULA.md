# MCTS统一公式设计文档

## 概述

本文档描述了MCTS（蒙特卡洛树搜索）的统一公式设计，旨在简化参数、统一逻辑，并通过"黄金轨迹价值回传"机制自然优先深层SFT节点。

## 核心设计思想

**用"黄金轨迹节点价值回传"替代复杂的参数和逻辑判断**

核心洞察：
- 黄金轨迹（SFT轨迹）是成功路径，其价值应该通过backup回传到所有SFT节点
- 深层的SFT节点通过价值回传自然获得更高的Q值，从而在UCT选择中被优先
- 不需要额外的golden_bonus、depth_factor等参数

## 简化后的核心参数（仅4个）

```python
@dataclass
class SearchConfig:
    n_simulations: int = 50      # 模拟次数（迭代次数）
    max_depth: int = 30          # 最大搜索深度
    c_puct: float = 1.414        # UCT探索系数
    temperature: float = 0.7     # LLM采样温度（用于生成动作）
```

### 参数说明

| 参数 | 默认值 | 说明 | 调优建议 |
|------|--------|------|----------|
| `n_simulations` | 50 | MCTS迭代次数 | 复杂任务可增至100-200，简单任务可减至20-30 |
| `max_depth` | 30 | 最大搜索深度 | 根据任务最大步数设置，通常任务步数+5 |
| `c_puct` | 1.414 (√2) | UCT探索系数 | 增加以鼓励探索，减小以鼓励利用 |
| `temperature` | 0.7 | LLM采样温度 | 增加以增加多样性，减小以聚焦高概率动作 |

## 统一选择公式

### UCT分数计算

```
Score(node) = Q(node) + c_puct * B(node) * sqrt(ln(N_parent) / N_node)

其中：
- Q(node) = value_sum / visit_count                      # 平均价值（通过backup回传）
- B(node) = 1 + (is_golden_path ? min(1.0, depth/golden_depth) : 0)  # 黄金轨迹基础加成
- N_parent = 父节点访问次数
- N_node = 节点访问次数
```

### 黄金轨迹价值回传机制

在SFT轨迹构建完成后，执行强化回传：

```python
def _backup_golden(self, node, value):
    """黄金轨迹专用回传：使用更慢的衰减，让深层节点保留更多价值"""
    current = node
    golden_gamma = 0.95  # 比正常gamma更慢衰减

    while current is not None:
        current.visit_count += 1
        current.value_sum += value
        value = current.reward + golden_gamma * value
        current = current.parent
```

**关键特性**：
1. 使用 `golden_gamma = 0.95` 替代正常的 `gamma = 0.99`，使深层节点保留更多价值
2. 深层SFT节点通过价值回传自然获得更高的Q值
3. 不需要额外的深度相关参数

### 黄金轨迹基础加成 B(node)

```python
def get_golden_bonus(node):
    if not node.is_golden_path:
        return 1.0  # 非黄金轨迹节点无加成

    # 黄金轨迹节点获得基础加成，深层节点加成更高
    relative_depth = node.stats.depth / max(1, node.golden_depth_ref)
    return 1.0 + min(1.0, relative_depth)  # 最大2.0倍加成
```

## 扩展预算公式（自然分配）

不需要 `sft_branch_budget` 参数，使用自然分配：

```
Budget(node) = max(1, c_puct * H(node) / H_avg)

其中：
- H(node) = 节点的动作熵（来自LLM）
- H_avg = 所有可扩展节点的平均熵
- c_puct = UCT探索系数（复用同一参数）
```

这样熵高的节点（不确定性高）自动获得更多预算。

## 被移除的参数

以下参数在新设计中不再需要：

| 移除的参数 | 原用途 | 替代方案 |
|-----------|--------|----------|
| `gamma` | 折扣因子 | 使用固定值0.99（标准MCTS） |
| `use_puct` | 是否使用PUCT | 统一使用UCT |
| `n_actions_per_expansion` | 每次扩展动作数 | 使用熵自适应分配 |
| `sft_branch_budget` | SFT节点总预算 | 使用熵自适应分配 |
| `top_p` | nucleus sampling | 使用temperature控制 |
| `max_tokens` | 最大token数 | 由模型配置决定 |
| `value_weight` | 价值评估权重 | 简化为终端奖励评估 |
| `use_value_eval` | 是否使用LLM评估 | 简化为终端奖励评估 |
| `evaluation_mode` | 评估模式 | 统一为terminal_only |

## 与其他MCTS实现的对比

### 标准AlphaZero MCTS

```
Score = Q + c_puct * P * sqrt(N_parent) / (1 + N_node)

其中P是先验概率（来自神经网络）
```

**区别**：我们的实现使用LLM替代神经网络，B(node)替代先验概率P的调整。

### 原始UCT公式

```
Score = Q + c * sqrt(2 * ln(N_parent) / N_node)
```

**区别**：我们添加了黄金轨迹基础加成B(node)，并将sqrt(2)吸收到c_puct中。

### 我们的统一公式

```
Score = Q + c_puct * B(node) * sqrt(ln(N_parent) / N_node)
```

特点：
1. 简化为单一参数c_puct控制探索
2. B(node)自然优先黄金轨迹节点
3. 价值回传使深层SFT节点获得更高Q值

## 实现要点

### 1. 价值回传的时序

```
_build_tree_from_sft():
    1. 构建SFT轨迹树
    2. 如果终止节点成功：
       调用 _backup_golden(terminal_node, reward)
    3. 所有SFT节点获得正Q值，深层节点Q值更高
```

### 2. 选择阶段的优先级

```
_select():
    1. 局部选择沿UCT分数向下遍历
    2. 深层SFT节点由于Q值高，更容易被选中
    3. 全局选择作为备选
```

### 3. 扩展预算的分配

```
_expansion_budget():
    1. 计算所有可扩展节点的平均熵H_avg
    2. 每个节点的预算 = max(1, c_puct * H(node) / H_avg)
    3. 熵高的节点（不确定性高）获得更多预算
```

## 参数调优指南

### 场景1：探索不足（总是选择相同路径）

- 增加 `c_puct` 到 2.0-3.0
- 增加 `temperature` 到 1.0-1.5

### 场景2：探索过度（分散在太多路径）

- 减小 `c_puct` 到 1.0
- 减小 `temperature` 到 0.5

### 场景3：深层节点难以找到

- 增加 `n_simulations` 到 100-200
- 检查 `_backup_golden` 是否正常工作（深层节点Q值应>0.5）

### 场景4：SFT轨迹被忽视

- 确认 `is_golden_path` 正确标记
- 检查 `golden_gamma` 回传是否执行
- 增加 `c_puct` 以放大B(node)的影响

## 验证方法

1. **树结构可视化**：检查SFT节点的Q值和访问次数
2. **日志分析**：确认 `_backup_golden` 被调用且深层节点获得正Q值
3. **对比实验**：对比修改前后的关键决策点准确率

## 代码变更总结

### 修改的文件

1. `mcts_llm/core/searcher.py`
   - 简化 `SearchConfig`（4个参数）
   - 添加 `_backup_golden` 方法
   - 移除 `_global_select` 中的硬编码阈值
   - 简化扩展预算计算

2. `mcts_llm/core/node.py`
   - 简化 `uct_score` 计算
   - 添加 `get_golden_bonus` 方法
   - 移除 `depth_factor` 和 `failure_penalty`

3. `docs/MCTS_UNIFIED_FORMULA.md`（本文档）
   - 完整的设计说明
   - 参数调优指南
   - 与其他实现的对比

## 预期效果

1. **参数减少**：从16+个减少到4个核心参数
2. **深层SFT节点优先**：通过价值回传自然获得更高Q值
3. **更平滑的深度衰减**：通过gamma控制，而非硬编码阈值
4. **更易于理解和调优**：统一公式，行为可预测
