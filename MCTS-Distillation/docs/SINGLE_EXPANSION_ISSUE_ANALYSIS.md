# MCTS 单次扩展问题分析与解决方案

## 问题描述

在使用 SFT 轨迹初始化 MCTS 后，运行 100 次 MCTS 迭代，但搜索树只比原始黄金轨迹多了一个分支，没有继续扩展。

**使用的配置** (`run_qwen_alfworld_sft.sh`):
- 模型: Qwen2.5-3B-Instruct
- 选择策略: PUCT
- c_puct: 1.414
- n_actions: 3
- n_simulations: 100

## 问题现象

```
预期树结构 (n_actions=3):
                    root (3 children)
                   /    |    \
                node1  new1  new2
               /  |  \
            node2 new3 new4
            ...

实际树结构:
                    root (3 children)
                   /    |    \
                node1  new1  new2
               /
            node2
           /
        node3
```

- 树大小: ~10-15 节点 (预期: 100-300+)
- 非黄金路径节点: 1-2 个 (预期: 100+)
- 新分支访问次数: 几乎为 0

## 根本原因分析

### 1. 探索-利用失衡

PUCT 公式:
```
PUCT(s,a) = Q(s,a) + c * P(s,a) * sqrt(N_parent) / (1 + N_node)
```

| 节点类型 | visit_count | Q值 | PUCT分数 |
|---------|------------|-----|---------|
| 黄金路径 (node1) | 1 | 0.8 | ~1.8 (高) |
| 新分支 (new1) | 0 | 0 | ~1.2 (低) |
| 新分支 (new2) | 0 | 0 | ~1.2 (低) |

**问题**: PUCT 因高 Q 值持续选择黄金路径，新分支难以获得访问机会。

### 2. Selection 过程分析

假设黄金路径: root → node1 → node2 → node3 → node4 (terminal)

#### 迭代 1
```
Selection:  root (children=1 < 3) → 停止
Expansion:  扩展 root，生成 2 个新节点 (new1, new2)
Result:     root.children = 3
```

#### 迭代 2-100
```
Selection:
  1. root (children=3 >= 3) → 继续
  2. PUCT 选择: node1 (分数最高) → 继续
  3. node1 (children=1 < 3) → 停止

Expansion:  扩展 node1
Result:     node1.children = 3
```

#### 问题模式
- 前几次迭代: 沿着黄金路径逐层扩展 (node1 → node2 → node3...)
- 新分支 (new1, new2): visit_count 始终为 0
- PUCT 持续选择黄金路径
- **新分支几乎没有被选择的机会!**

### 3. 关键因素总结

| 因素 | 说明 |
|-----|------|
| **高 Q 值偏好** | 黄金路径节点有成功的奖励 (0.8+)，新分支 Q 值为 0 |
| **Visit Count 马太效应** | 已访问节点获得更多访问，未访问节点被忽略 |
| **探索系数太小** | c_puct=1.414 对 PUCT 来说探索不足 |
| **无强制探索** | 没有 epsilon-greedy 的随机探索机制 |

## 解决方案

### 方案 1: 增大探索系数 (最简单)

修改 `run_qwen_alfworld_sft.sh`:

```bash
# 修改前
C_PUCT=1.414
SELECTION_STRATEGY="puct"

# 修改后
C_PUCT=5.0  # 增大到 5.0
SELECTION_STRATEGY="puct"
```

**原理**: 增大 c_puct 使探索项权重增加，帮助 visit_count=0 的新分支获得更多机会。

### 方案 2: 使用 Epsilon-Greedy (推荐)

修改 `run_qwen_alfworld_sft.sh`:

```bash
# 修改前
C_PUCT=1.414
SELECTION_STRATEGY="puct"

# 修改后
SELECTION_STRATEGY="epsilon_greedy"
EPSILON=0.3  # 30% 概率随机探索
```

**原理**: 强制随机选择子节点，确保新分支获得访问。

### 方案 3: 代码修复 - 添加新节点优先探索

修改 `mcts_llm/core/strategies.py`:

```python
class PUCTSelection(SelectionStrategy):
    def __init__(self, c_puct: float = 1.0, zero_visit_bonus: float = 2.0):
        self.c_puct = c_puct
        self.zero_visit_bonus = zero_visit_bonus  # 新增

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        if not node.children:
            return None

        best_action = None
        best_score = -float('inf')

        for action, child in node.children.items():
            score = child.puct_score(node.visit_count, self.c_puct)

            # 新增: 为未访问节点添加额外探索奖励
            if child.visit_count == 0:
                score += self.zero_visit_bonus

            if score > best_score:
                best_score = score
                best_action = action

        return best_action, node.children[best_action]
```

## 推荐配置

### 快速修复 (无需改代码)

```bash
#!/bin/bash
# run_qwen_alfworld_sft_fixed.sh

# ... 其他配置 ...

# MCTS配置
N_SIMULATIONS=100
N_ACTIONS=3

# 选择策略配置 - 使用 epsilon_greedy 强制探索
SELECTION_STRATEGY="epsilon_greedy"
EPSILON=0.3  # 30% 概率随机探索
C_PUCT=1.414

# ... 其余配置 ...
```

### 渐进式调参建议

如果 epsilon_greedy 探索过度，可以逐步调整:

| 阶段 | EPSILON | 说明 |
|-----|---------|------|
| 初期 | 0.3 | 高探索，确保新分支被访问 |
| 中期 | 0.2 | 平衡探索与利用 |
| 后期 | 0.1 | 更多利用，聚焦高 Q 值区域 |

## 验证修复效果

### 检查指标

```python
import json

with open("mcts_results/task_0000_mcts.json", "r") as f:
    data = json.load(f)

print(f"总节点数: {data['tree_size']}")
print(f"黄金路径节点数: {len([n for n in data['nodes'] if n['is_golden_path']])}")
print(f"非黄金路径节点数: {len([n for n in data['nodes'] if not n['is_golden_path']])}")

# 检查新分支的访问分布
new_branch_visits = [n['visit_count'] for n in data['nodes'] if not n['is_golden_path']]
print(f"新分支访问次数: {new_branch_visits}")
```

### 预期结果对比

| 指标 | 修复前 | 修复后 |
|-----|--------|--------|
| 树大小 | 10-15 | 200-400+ |
| 黄金路径节点 | 5 | 5 |
| 非黄金路径节点 | 1-2 | 200+ |
| 新分支平均访问 | ~0 | 2-5 |
| 搜索深度 | 5 | 8-15 |

## 相关文档

- `SFT_MCTS_FRAMEWORK.md` - SFT-MCTS 框架设计
- `AGENTS.md` - 调试经验总结
- `run_qwen_alfworld_sft.sh` - 启动脚本
