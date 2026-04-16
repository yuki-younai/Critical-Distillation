# MCTS 不扩展问题分析

## 问题描述

SFT 轨迹构建成功后，MCTS 迭代过程中不会进行任何扩展。

## 根本原因

### 1. SFT 构建后的树结构

```
root (visit_count=0, children=1)
  └─ node1 (visit_count=0, is_golden_path=True, children=1)
      └─ node2 (visit_count=0, is_golden_path=True, children=1)
          └─ node3 (visit_count=0, is_golden_path=True, children=1)
              └─ node4 (visit_count=0, is_golden_path=True, is_terminal=True, children=0)
```

所有黄金路径节点的 `visit_count` 初始值都是 0。

### 2. MCTS 迭代流程

#### 第一次迭代

1. **Selection**：
   - 从 root 开始，选择策略（UCT/PUCT）选择子节点
   - 因为只有一条路径（黄金路径），一直选择到 node4（终止节点）

2. **Expansion**：
   ```python
   if not leaf.is_terminal and leaf.visit_count > 0:
       self._expand(leaf, i + 1)
   ```
   - `leaf = node4`
   - `node4.is_terminal = True` → 条件不满足
   - **不扩展**

3. **Evaluation**：返回 `node4.reward = 1.0`

4. **Backup**：从 node4 回溯到 root
   - 所有节点的 `visit_count` +1
   - 更新 `value_sum`

#### 第二次及后续迭代

1. **Selection**：
   - 从 root 开始
   - 黄金路径的节点 visit_count 更高，UCT/PUCT 倾向于选择它们
   - 再次到达 node4（终止节点）

2. **Expansion**：
   - `node4.is_terminal = True` → **不扩展**

3. **Backup**：继续增加访问次数

### 3. 问题总结

**Selection 策略总是选择黄金路径**，原因：
- 黄金路径是唯一的路径（初始时）
- 黄金路径的节点被访问过，visit_count 更高
- UCT/PUCT 的 exploitation 项（Q 值）会倾向于选择高访问次数的节点
- 最终总是到达终止节点，无法扩展

**扩展条件的问题**：
```python
if not leaf.is_terminal and leaf.visit_count > 0:
```
- 第一次到达节点时，`visit_count = 0`，不扩展
- 第二次到达节点时，`visit_count > 0`，但如果是终止节点，仍然不扩展
- 对于黄金路径的中间节点，第一次到达时不扩展，第二次到达时已经有子节点（不是叶子），不会被选为 leaf

## 解决方案

### 方案 1：初始化黄金路径节点的 visit_count（推荐）

在 `_build_tree_from_sft` 中，给黄金路径节点设置初始 visit_count：

```python
# 在 _build_tree_from_sft 方法中
child.visit_count = 1  # 标记为已访问
```

**优点**：
- 简单直接
- 黄金路径节点在第一次被选中时就可以扩展
- 符合 MCTS 的语义（这些节点确实被"访问"过）

**缺点**：
- 改变了 MCTS 的标准语义

### 方案 2：修改扩展条件

```python
# 修改前
if not leaf.is_terminal and leaf.visit_count > 0:
    self._expand(leaf, i + 1)

# 修改后
if not leaf.is_terminal:
    self._expand(leaf, i + 1)
```

**优点**：
- 更符合直觉：叶子节点就应该被扩展
- 不改变节点的初始状态

**缺点**：
- 可能导致第一次访问就扩展，增加计算成本
- 与标准 MCTS 的"先访问再扩展"策略不一致

### 方案 3：在 Selection 中添加探索机制

修改 Selection 策略，增加对未访问节点的探索：

```python
# 在选择策略中
if child.visit_count == 0:
    # 未访问的节点给予高优先级
    return float('inf')
```

**优点**：
- 鼓励探索新节点
- 符合 MCTS 的探索-利用平衡

**缺点**：
- 需要修改选择策略
- 可能影响收敛速度

### 方案 4：强制在黄金路径中间节点扩展

在 MCTS 迭代开始时，强制扩展黄金路径的中间节点：

```python
# 在 search 方法中，SFT 构建后
if sft_trajectory:
    self._build_tree_from_sft(sft_trajectory, initial_messages)
    # 强制扩展黄金路径的中间节点
    for node in self.golden_path_nodes[:-1]:  # 排除终止节点
        if not node.is_terminal and len(node.children) < self.config.n_actions_per_expansion:
            self._expand(node, 0)
```

**优点**：
- 确保黄金路径周围有探索空间
- 不改变 MCTS 的标准流程

**缺点**：
- 增加了初始化成本
- 可能扩展不必要的节点

## 推荐方案

**方案 1 + 方案 2 的组合**：

1. 在 `_build_tree_from_sft` 中，给黄金路径节点设置 `visit_count = 1`
2. 修改扩展条件为 `if not leaf.is_terminal:`

这样可以确保：
- 黄金路径节点在第一次被选中时就可以扩展
- 所有非终止的叶子节点都会被扩展
- 符合 SFT-MCTS 的设计目标：在黄金路径周围探索

## 实现

### 修改 1：`_build_tree_from_sft`

```python
child = current.add_child(...)
child.visit_count = 1  # 标记为已访问
child.is_golden_path = True
```

### 修改 2：`search` 方法

```python
# Expansion: 使用LLM扩展节点
if not leaf.is_terminal:  # 移除 visit_count > 0 的条件
    self._expand(leaf, i + 1)
    # ...
```

## 验证

修改后，运行测试：

```bash
python test_sft_fix.py --n_samples 1 --verbose
```

**预期结果**：
- 黄金路径构建成功
- MCTS 迭代时，在黄金路径的中间节点进行扩展
- 树的大小增长（不再只有黄金路径）
- 日志显示扩展信息

**检查点**：
1. 黄金路径节点的 visit_count 初始值为 1
2. MCTS 迭代时，日志显示 "Expanded node" 信息
3. 最终树的大小 > 黄金路径节点数
