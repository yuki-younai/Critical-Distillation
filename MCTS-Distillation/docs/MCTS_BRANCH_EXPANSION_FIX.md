# MCTS 分支扩展问题修复

## 问题描述

即使修复了 `visit_count` 和扩展条件，MCTS 仍然不会进行分支扩展。

## 根本原因

### Selection 逻辑的问题

**当前 Selection 逻辑**：
```python
while not current.is_leaf and not current.is_terminal and depth < self.config.max_depth:
    # 选择子节点
    current = child
```

**is_leaf 的定义**：
```python
def is_leaf(self) -> bool:
    return len(self.children) == 0
```

### 问题分析

1. **黄金路径结构**：
   ```
   root (children=1)
     └─ node1 (children=1, is_golden_path=True)
         └─ node2 (children=1, is_golden_path=True)
             └─ node3 (children=1, is_golden_path=True)
                 └─ node4 (children=0, is_golden_path=True, is_terminal=True)
   ```

2. **第一次迭代**：
   - Selection: root → node1 → node2 → node3 → node4
   - node1/node2/node3 都不是叶子（有 1 个子节点）
   - 一直选择到 node4（终止节点）
   - Expansion: node4 是终止节点，不扩展

3. **第二次及后续迭代**：
   - Selection: 仍然选择 root → node1 → node2 → node3 → node4
   - 因为黄金路径的节点 visit_count 更高，UCT/PUCT 倾向于选择它们
   - 仍然到达终止节点，不扩展

### 核心问题

**Selection 总是选择到终止节点**，因为：
- 黄金路径的中间节点不是叶子（有子节点）
- Selection 会一直遍历到终止节点
- 终止节点不会被扩展
- **需要在黄金路径的中间节点停止并扩展**

## 解决方案

### 方案对比

| 方案 | 描述 | 优点 | 缺点 |
|------|------|------|------|
| **A** | 修改 `is_leaf` 定义 | 简单直接 | 改变了叶子节点的语义 |
| **B** | 修改 Selection 逻辑 | 符合 MCTS 语义 | 需要修改核心逻辑 |
| **C** | 强制扩展黄金路径 | 不改变 MCTS 流程 | 增加初始化成本 |

### 选择方案 B：修改 Selection 逻辑

**原因**：
- 符合 MCTS 的语义：节点需要扩展时就停止选择
- 不改变 `is_leaf` 的定义
- 适用于所有节点，不仅仅是黄金路径

## 实现

### 修改 `_select` 方法

**位置**：`mcts_llm/core/searcher.py:_select`

**修改前**：
```python
while not current.is_leaf and not current.is_terminal and depth < self.config.max_depth:
    result = self.selection_strategy.select(current)
    if result is None:
        break
    action, child = result
    current = child
    depth += 1
```

**修改后**：
```python
while not current.is_terminal and depth < self.config.max_depth:
    # 检查是否需要扩展（子节点数不足）
    if len(current.children) < self.config.n_actions_per_expansion:
        # 子节点数不足，停止选择，返回该节点进行扩展
        break

    # 选择子节点
    result = self.selection_strategy.select(current)
    if result is None:
        break
    action, child = result
    current = child
    depth += 1
```

**关键改动**：
1. 移除 `not current.is_leaf` 条件
2. 添加子节点数检查：`len(current.children) < self.config.n_actions_per_expansion`
3. 如果子节点数不足，停止选择，返回该节点进行扩展

## 预期效果

### 修复前

```
MCTS 迭代 1:
  Selection: root → node1 → node2 → node3 → node4 (终止)
  Expansion: 不扩展（is_terminal=True）

MCTS 迭代 2:
  Selection: root → node1 → node2 → node3 → node4 (终止)
  Expansion: 不扩展（is_terminal=True）

...（重复）

结果：树大小 = 5（只有黄金路径）
```

### 修复后

```
MCTS 迭代 1:
  Selection: root → node1 → node2 → node3 → node4 (终止)
  Expansion: 不扩展（is_terminal=True）
  Backup: 所有节点 visit_count +1

MCTS 迭代 2:
  Selection: root (children=1 < 3, 停止)
  Expansion: 扩展 root，生成 2 个新子节点（已有 1 个）
  Evaluation: 评估第一个新子节点
  Backup: 更新路径

MCTS 迭代 3:
  Selection: root → new_child1 (children=0 < 3, 停止)
  Expansion: 扩展 new_child1，生成 3 个新子节点
  ...

MCTS 迭代 N:
  Selection: root → node1 (children=1 < 3, 停止)
  Expansion: 扩展 node1，生成 2 个新子节点
  ...

结果：树大小 >> 5（黄金路径 + 大量探索分支）
```

## 验证步骤

### 1. 运行测试脚本

```bash
python test_sft_fix.py --n_samples 1 --verbose
```

**检查点**：
- [ ] 黄金路径构建成功（4 个节点）
- [ ] MCTS 迭代时显示 "Attempting expansion..."
- [ ] 日志显示 "Expansion check: existing_children=1, n_actions_per_expansion=3, n_needed=2"
- [ ] 最终树的大小远大于 5

### 2. 检查日志输出

**预期日志**：
```
[Iter 1] Selected leaf:
  - is_leaf: False
  - is_terminal: True
  - is_golden_path: True
  - visit_count: 1
  - children: 0
  - depth: 4
  - Skipped expansion (terminal node)

[Iter 2] Selected leaf:
  - is_leaf: False
  - is_terminal: False
  - is_golden_path: False
  - visit_count: 0
  - children: 0
  - depth: 1
  - Attempting expansion...
  - Expansion check: existing_children=0, n_actions_per_expansion=3, n_needed=3
  Expanded node: requested=3, generated=3, new_children=3, total_children=3
```

### 3. 运行完整 MCTS

```bash
./run_qwen_alfworld_sft.sh
```

**检查日志**：
```
[*] Building tree from SFT trajectory (4 steps)
  ...
  [+] SFT trajectory completed successfully at step 4, final_reward=1.00
[+] Built tree with 5 nodes, depth 4

  MCTS Iter 10/100, time=0.123s, tree_size=35  ← 树在快速增长
  MCTS Iter 20/100, time=0.115s, tree_size=65
  MCTS Iter 50/100, time=0.118s, tree_size=156
  MCTS Iter 100/100, time=0.120s, tree_size=305

[Search completed]
  Tree size: 305  ← 远大于 5
  Tree depth: 12
  Root visits: 100
```

## 相关修改

### 之前的修复

1. ✅ SFT 轨迹提取不完整 - 添加最后一个动作
2. ✅ 动作显示不一致 - 添加 `full_action` 字段
3. ✅ 黄金路径节点 visit_count = 0 - 设置为 1
4. ✅ 扩展条件过于严格 - 移除 `visit_count > 0` 限制

### 本次修复

5. ✅ **Selection 总是选择到终止节点** - 修改 Selection 逻辑，在子节点数不足时停止

## 总结

通过修改 Selection 逻辑，在节点的子节点数不足 `n_actions_per_expansion` 时停止选择，使得 MCTS 可以在黄金路径的中间节点进行扩展，从而实现真正的分支探索。

这是 SFT-MCTS 框架的核心功能：**在黄金路径周围进行探索**。
