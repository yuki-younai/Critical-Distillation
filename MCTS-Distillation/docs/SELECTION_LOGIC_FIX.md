# MCTS Selection 逻辑修复文档

## 问题描述

根据 `ROOT_ONLY_EXPANSION_BUG.md` 的分析，MCTS 搜索存在以下问题：
- **只扩展了根节点一层**，生成的子节点都没有被扩展
- **所有节点价值为0**（包括终止节点和根节点）
- **UCB/UCT 为0** 或无穷大

## 根本原因

### 原来的 Selection 逻辑（有问题的）

```python
def _select(self, node: MCTSNode) -> MCTSNode:
    current = node
    depth = 0

    while not current.is_terminal and depth < self.config.max_depth:
        # 问题所在：在子节点数不足时就停止
        if len(current.children) < self.config.n_actions_per_expansion:
            break  # 子节点不足，停止选择

        # 选择子节点
        result = self.selection_strategy.select(current)
        action, child = result
        current = child
        depth += 1

    return current
```

**问题分析：**

假设黄金路径（SFT初始化）：
```
root (children=1, is_golden_path=True)
  └─ node1 (children=1, is_golden_path=True, visit_count=1)
      └─ node2 (children=1, is_golden_path=True, visit_count=1)
          └─ node3 (children=1, is_golden_path=True, visit_count=1)
              └─ node4 (children=0, is_golden_path=True, visit_count=1, is_terminal=True, reward=1.0)
```

配置：`n_actions_per_expansion = 3`

**第1次迭代：**
- Selection: root.children = 1 < 3 → **停止**，返回 root
- Expansion: 扩展 root，生成2个新节点
- Evaluation: 新节点的 Q = 0（非终止）
- Backup: 所有节点 Q = 0

**第2次迭代：**
- Selection: root.children = 3 ≥ 3 → 继续
  - 选择子节点（可能是 node1 或新节点）
  - 如果选择 node1: node1.children = 1 < 3 → **停止**
- 永远无法到达终止节点 node4

### 关键问题

1. **永远无法到达终止节点**：因为黄金路径节点只有1个子节点，而 `n_actions_per_expansion=3`，所以 Selection 总是在第一层就停止
2. **终止节点的 reward 无法传播**：只有访问到终止节点时才能获得 reward=1
3. **所有 Q 值保持为 0**：因为没有 reward 传播

## 修复方案

### 修复后的 Selection 逻辑

```python
def _select(self, node: MCTSNode) -> MCTSNode:
    """
    Selection阶段：从根到叶子

    关键修复：走到真正的叶子节点（没有子节点）或终止节点，
    不要在子节点数不足时就停止。
    """
    current = node
    depth = 0

    # 修复：走到真正的叶子节点（没有子节点）或终止节点
    while not current.is_terminal and not current.is_leaf and depth < self.config.max_depth:
        result = self.selection_strategy.select(current)
        if result is None:
            break
        action, child = result
        current = child
        depth += 1

    # 超过max_depth时，标记为终止
    if depth >= self.config.max_depth and not current.is_terminal:
        current.is_terminal = True
        current.reward = 0.0

    return current
```

**关键改变：**
- 停止条件从 `children < n_actions` 改为 `is_leaf`（没有子节点）
- 这样 Selection 可以遍历到深层节点，包括终止节点

### 修复后的 Expansion 决策

在 `search()` 方法中：

```python
# Expansion: 只有在需要扩展且非终止时才扩展
# 需要扩展的条件：子节点数 < n_actions_per_expansion
if not leaf.is_terminal and len(leaf.children) < self.config.n_actions_per_expansion:
    self._expand(leaf, i + 1)
    if leaf.children:
        eval_node = list(leaf.children.values())[0]
    else:
        eval_node = leaf
else:
    eval_node = leaf
```

**逻辑说明：**
- Selection 返回的节点可能是：叶子节点、终止节点、或中间节点
- 只有非终止且子节点数不足的节点才需要扩展
- 终止节点直接评估其 reward

## 修复后的行为

### 第1次迭代
```
Selection:  root → node1 → node2 → node3 → node4 (terminal)
Expansion:  跳过 (node4是终止节点)
Evaluation: node4.is_terminal=True → return 1.0
Backup:
  - node4: visit=2, value_sum += 1 → Q=0.5
  - node3: visit=2, value_sum += 1*gamma → Q>0
  - node2: visit=2, value_sum += 1*gamma^2 → Q>0
  - node1: visit=2, value_sum += 1*gamma^3 → Q>0
  - root: visit=2, value_sum += 1*gamma^4 → Q>0
```

### 第2次迭代
```
Selection:  root (3 children) → 继续
            选择子节点（根据PUCT/UCT分数）
            ...
```

现在 Selection 可以到达终止节点，reward 可以传播，Q 值可以更新，探索可以正常进行。

## 修改的文件

1. **`mcts_llm/core/searcher.py`**
   - `_select()` 方法：修复停止条件，走到真正的叶子节点
   - `search()` 方法：调整扩展决策逻辑

2. **`run_qwen_alfworld_sft_fixed.sh`**
   - 使用 PUCT 策略
   - 移除不必要的 epsilon_greedy 和 zero_visit_bonus

## 验证

运行修复后的脚本：
```bash
./run_qwen_alfworld_sft_fixed.sh
```

检查输出：
- 树大小应该 > 100（而不是 ~10）
- 终止节点应该被访问到
- Q 值应该不为 0
