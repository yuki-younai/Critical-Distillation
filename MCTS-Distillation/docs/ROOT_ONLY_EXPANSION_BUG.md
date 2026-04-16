# MCTS 仅扩展根节点问题深度分析

## 问题现象

1. **只扩展了根节点一层**，生成的子节点都没有被扩展
2. **所有节点价值为0**（包括终止节点和根节点）
3. **UCB/UCT 为0** 或无穷大

## 根本原因：Selection 与 SFT 初始化的冲突

### SFT 构建的初始树结构

```
root (children=1, is_golden_path=True)
  └─ node1 (children=1, is_golden_path=True, visit_count=1)
      └─ node2 (children=1, is_golden_path=True, visit_count=1)
          └─ node3 (children=1, is_golden_path=True, visit_count=1)
              └─ node4 (children=0, is_golden_path=True, visit_count=1, is_terminal=True, reward=1.0)
```

注意：SFT构建时设置了 `visit_count=1` 和 `is_terminal=True`，但**没有调用 Backup**，所以只有终止节点有 reward，其他节点 Q=0。

### Selection 逻辑 (n_actions_per_expansion=3)

```python
def _select(self, node):
    current = node
    depth = 0

    while not current.is_terminal and depth < max_depth:
        # 检查是否需要扩展
        if len(current.children) < self.config.n_actions_per_expansion:
            break  # 子节点不足，停止选择

        # 选择子节点
        result = self.selection_strategy.select(current)
        action, child = result
        current = child
        depth += 1

    return current
```

### 迭代过程分析

#### 第1次迭代
```
Selection:
  - root: children=1 < 3 → 停止！返回 root
Expansion:
  - 扩展 root，生成2个新节点
  - root.children = 3 (node1 + new1 + new2)
  - 选择 new1 作为 eval_node
Evaluation:
  - new1.is_terminal = False → return 0.0
Backup:
  - new1: visit=1, value_sum += 0 → Q=0
  - root: visit=1, value_sum += 0 → Q=0
```

#### 第2次迭代
```
Selection:
  - root: children=3 >= 3 → 继续
  - 选择子节点：
    - node1: visit=1, Q=0
    - new1: visit=1, Q=0
    - new2: visit=0 → UCT=inf (最高！)
  - 选择 new2
  - new2: children=0 < 3 → 停止！返回 new2
Expansion:
  - 扩展 new2
  - new2.children = 3
```

#### 第3次及后续迭代
```
Selection 模式：
  1. root (3 children) → 继续
  2. 选择某个第一层子节点
     - node1: 1 child < 3 → 停止！
     - new1: 3 children → 继续
     - new2: 3 children → 继续

  如果选择了 node1:
    - 停止在 node1，扩展它
    - node1.children = 3

  如果选择了 new1 或 new2:
    - 它们有3个子节点（都是叶子），继续
    - 选择它们的子节点（叶子）→ children=0 < 3 → 停止
    - 扩展 new1/new2 的子节点
```

### 关键问题

**问题1：永远无法到达终止节点 node4**

因为 Selection 的停止条件是 `len(children) < n_actions`，而：
- node1, node2, node3 都只有 1 个子节点（黄金路径）
- 1 < 3，所以 Selection 总是在 node1/node2/node3 停止
- **永远不会遍历到 node4**

```
遍历路径：
  第1次: root → 停止
  第2次: root → new2 → 停止
  第3次: root → node1 → 停止  (node1只有1个子节点！)
  第4次: root → new1 → new1_child1 → 停止
  ...
  永远不会: root → node1 → node2 → node3 → node4
```

**问题2：终止节点的 reward 没有被传播**

- 只有选择到终止节点时，_evaluate 才返回 reward=1
- 但 Selection 永远到不了终止节点
- 所以 Backup 总是传播 value=0
- 所有节点的 Q 值保持为 0

**问题3：UCB/UCT 异常**

- 节点 Q=0
- 父节点 visit=1 时，ln(1)=0，exploration=0
- 所以 UCT = 0（不是无穷大，因为代码中 visit=0 时才返回 inf）
- 所有已访问节点的 UCT 都是 0

## 为什么之前没发现这个问题？

在之前的修复中 (`SFT_MCTS_FRAMEWORK.md`)，修改了 Selection 逻辑：
```python
# 修复前
while not current.is_leaf and not current.is_terminal:
    current = select_child(current)

# 修复后
while not current.is_terminal and depth < max_depth:
    if len(current.children) < n_actions_per_expansion:
        break
    current = select_child(current)
```

这个修复**破坏了到达深层节点的能力**！

原来的 `is_leaf` 判断只有没有子节点时才停止，可以一直走到终止节点。
新的 `children < n_actions` 在部分扩展的节点就停止，无法到达深层。

## 解决方案

### 方案1：恢复原始 Selection 逻辑（推荐）

```python
def _select(self, node: MCTSNode) -> MCTSNode:
    """
    Selection阶段：从根到叶子

    修复：
    - 黄金路径节点只有1个子节点，但不应该在这里停止
    - 应该走到叶子节点（没有子节点）或终止节点
    - 扩展决策放在其他地方
    """
    current = node
    depth = 0

    while not current.is_terminal and not current.is_leaf and depth < self.config.max_depth:
        result = self.selection_strategy.select(current)
        if result is None:
            break
        action, child = result
        current = child
        depth += 1

    return current
```

然后修改 `search()` 中的扩展决策：
```python
def search(self, ...):
    for i in range(n_simulations):
        leaf = self._select(root)

        # 判断是否需要扩展
        if not leaf.is_terminal and len(leaf.children) < n_actions_per_expansion:
            self._expand(leaf, i + 1)
            if leaf.children:
                eval_node = list(leaf.children.values())[0]
            else:
                eval_node = leaf
        else:
            eval_node = leaf

        value = self._evaluate(eval_node)
        self._backup(eval_node, value)
```

### 方案2：让 Selection 优先遍历黄金路径

修改 Selection 策略，优先选择 `is_golden_path=True` 的子节点：

```python
class UCTSelection(SelectionStrategy):
    def select(self, node):
        # 优先选择黄金路径子节点
        golden_children = [(a, c) for a, c in node.children.items() if c.is_golden_path]
        if golden_children:
            # 在黄金路径子节点中选择
            return max(golden_children, key=lambda x: x[1].uct_score(...))

        # 否则正常选择
        return max(node.children.items(), key=lambda x: x[1].uct_score(...))
```

### 方案3：强制探索到终止节点（临时修复）

在 Selection 中添加特殊处理：

```python
def _select(self, node):
    current = node
    depth = 0

    while not current.is_terminal and depth < max_depth:
        # 如果是黄金路径节点且有子节点，优先继续遍历
        if current.is_golden_path and len(current.children) == 1:
            # 继续遍历黄金路径
            child = list(current.children.values())[0]
            current = child
            depth += 1
            continue

        # 正常逻辑
        if len(current.children) < n_actions_per_expansion:
            break

        result = self.selection_strategy.select(current)
        if result is None:
            break
        action, child = result
        current = child
        depth += 1

    return current
```

## 验证修复

修复后预期行为：

```
第1次迭代:
  Selection: root → node1 → node2 → node3 → node4 (terminal)
  Expansion: 跳过 (node4是终止节点)
  Evaluation: node4.is_terminal=True → return 1.0
  Backup:
    - node4: visit=2, value_sum += 1 → Q=0.5
    - node3: visit=2, value_sum += 1*gamma → Q>0
    - node2: visit=2, value_sum += 1*gamma^2 → Q>0
    - node1: visit=2, value_sum += 1*gamma^3 → Q>0
    - root: visit=2, value_sum += 1*gamma^4 → Q>0

第2次迭代:
  Selection: root (3 children) → 继续
             选择子节点 (现在Q值有了)
             ...
```

## 修复代码

```python
# mcts_llm/core/searcher.py

def _select(self, node: MCTSNode) -> MCTSNode:
    """
    Selection阶段：从根到叶子

    修复：走到真正的叶子节点（没有子节点）或终止节点，
    而不是在部分扩展的节点停止
    """
    current = node
    depth = 0

    while not current.is_terminal and not current.is_leaf and depth < self.config.max_depth:
        result = self.selection_strategy.select(current)
        if result is None:
            break
        action, child = result
        current = child
        depth += 1

    # 超过max_depth时标记为终止
    if depth >= self.config.max_depth and not current.is_terminal:
        current.is_terminal = True
        current.reward = 0.0

    return current

def search(self, ...):
    for i in range(self.config.n_simulations):
        # Selection: 走到叶子或终止节点
        leaf = self._select(self.root)

        # Expansion: 只有在需要扩展且非终止时才扩展
        if not leaf.is_terminal and len(leaf.children) < self.config.n_actions_per_expansion:
            self._expand(leaf, i + 1)
            # 扩展后选择第一个新子节点进行评估
            if leaf.children:
                # 找到新创建的子节点（created_at == i+1）
                new_children = [c for c in leaf.children.values() if c.stats.created_at == i + 1]
                eval_node = new_children[0] if new_children else list(leaf.children.values())[0]
            else:
                eval_node = leaf
        else:
            eval_node = leaf

        # Evaluation
        value = self._evaluate(eval_node)

        # Backup
        self._backup(eval_node, value)
```

## 总结

| 问题 | 原因 | 修复 |
|-----|------|------|
| 只扩展根节点 | Selection 在 `children < n_actions` 时停止，无法到达深层节点 | 恢复到叶子节点停止 |
| 所有价值为0 | 终止节点从未被访问，reward 无法传播 | 让 Selection 能到达终止节点 |
| UCB为0 | 所有节点 Q=0，且 visit 导致 ln(N) 为0 | 修复价值传播后自然解决 |

**关键教训**：SFT-MCTS 的 Selection 逻辑与标准 MCTS 不同，黄金路径节点虽然有子节点但仍需要被遍历到终止节点。
