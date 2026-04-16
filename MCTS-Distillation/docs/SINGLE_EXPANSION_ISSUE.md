# 为什么 MCTS 只扩展一次？

## 问题

多次 MCTS 迭代后，只比原始轨迹多了一个分支，没有继续扩展。

## 根本原因

### Selection 逻辑问题

当前 Selection 逻辑：

```python
while not current.is_terminal and depth < self.config.max_depth:
    # 检查是否需要扩展（子节点数不足）
    if len(current.children) < self.config.n_actions_per_expansion:
        # 子节点数不足，停止选择，返回该节点进行扩展
        break

    # 选择子节点
    current = select_child(current)
```

### 问题分析

假设黄金路径：
```
root (children=1)
  └─ node1 (children=1, is_golden_path=True)
      └─ node2 (children=1, is_golden_path=True)
          └─ node3 (children=1, is_golden_path=True)
              └─ node4 (children=0, is_golden_path=True, is_terminal=True)
```

配置：`n_actions_per_expansion = 3`

#### 第一次迭代

1. **Selection**: 从 root 开始
   - root.children = 1 < 3 → **停止**
   - 返回 root

2. **Expansion**: 扩展 root
   - 生成 2 个新子节点
   - root.children = 3

3. **Backup**: 更新统计

#### 第二次迭代

1. **Selection**: 从 root 开始
   - root.children = 3 ≥ 3 → 继续
   - 选择子节点（可能是 node1 或新节点）

   **情况 A：选择 node1（黄金路径）**
   - node1.children = 1 < 3 → **停止**
   - 返回 node1

   **情况 B：选择新节点（new_child1）**
   - new_child1.children = 0 < 3 → **停止**
   - 返回 new_child1

2. **Expansion**: 扩展选中的节点

#### 第三次及后续迭代

**问题**：Selection 总是在第一个子节点数不足的节点停止！

- 如果选择黄金路径，在 node1 停止（children=1）
- 如果选择新分支，在新节点停止（children=0）
- **永远不会深入到黄金路径的深层节点**

### 为什么只多了一个分支？

因为：
1. 第一次迭代扩展了 root（从 1 个子节点到 3 个）
2. 后续迭代：
   - 如果选择黄金路径，在 node1 停止并扩展
   - 如果选择新分支，在新节点停止并扩展
3. **但是**，新分支的节点通常 visit_count 较低，Q 值不确定
4. UCT/PUCT 可能倾向于选择黄金路径（visit_count 高，Q 值高）
5. 但黄金路径的 node1 已经被扩展过一次了...

等等，让我重新思考...

## 重新分析

### 关键问题：node1 被扩展后会怎样？

假设 node1 在第二次迭代被扩展：
- node1.children = 1 → 3
- 现在 node1 有 3 个子节点

### 第三次迭代

1. **Selection**: 从 root 开始
   - root.children = 3 ≥ 3 → 继续
   - 选择 node1（假设）
   - node1.children = 3 ≥ 3 → **继续**！
   - 选择 node1 的子节点（可能是 node2 或新节点）

   **如果选择 node2（黄金路径）**:
   - node2.children = 1 < 3 → 停止
   - 扩展 node2

   **如果选择 node1 的新子节点**:
   - new_child.children = 0 < 3 → 停止
   - 扩展 new_child

这样应该可以继续扩展啊...

## 真正的问题：Selection 策略

问题可能在于 **Selection 策略总是选择相同的路径**！

### UCT/PUCT 的选择偏好

UCT 公式：
```
UCT(s,a) = Q(s,a) + c * sqrt(2 * ln(N(s)) / N(s,a))
```

PUCT 公式：
```
PUCT(s,a) = Q(s,a) + c * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
```

**问题**：
- 黄金路径的节点有高 Q 值（reward=1.0）
- 黄金路径的节点有高 visit_count
- 新分支的节点 Q 值未知（可能是 0）
- UCT/PUCT 可能总是选择黄金路径

### 为什么只扩展一次？

**假设**：
1. 第一次迭代扩展 root
2. 第二次迭代，Selection 选择黄金路径 node1，扩展它
3. 第三次迭代，Selection 又选择黄金路径 node1
   - 但 node1.children = 3 ≥ 3，继续
   - 选择 node2（黄金路径）
   - node2.children = 1 < 3，停止并扩展
4. 第四次迭代，Selection 又选择黄金路径...

**结果**：只沿着黄金路径扩展，没有探索新分支！

## 解决方案

### 方案 1：增加探索系数 c_puct

增大 `c_puct` 可以增加探索：
```bash
# 当前
C_PUCT=1.414

# 建议
C_PUCT=2.0  # 或更大
```

### 方案 2：使用 Epsilon-Greedy 策略

```bash
SELECTION_STRATEGY="epsilon_greedy"
EPSILON=0.2  # 20% 概率随机探索
```

### 方案 3：修改 Selection 逻辑（不推荐）

强制探索未充分访问的节点。

### 方案 4：检查新分支是否被评估

新分支的节点可能：
- 没有被选择（visit_count=0）
- 或者被选择了但 Q 值很低（失败了）

## 诊断步骤

### 1. 检查节点访问统计

```python
import json

with open("mcts_results/task_0000_mcts.json", "r") as f:
    data = json.load(f)

# 统计访问次数
for node in data["nodes"]:
    print(f"Node {node['node_id']}: "
          f"visit_count={node['visit_count']}, "
          f"q_value={node['q_value']:.3f}, "
          f"is_golden={node['is_golden_path']}, "
          f"children={len(node['children'])}")
```

### 2. 检查 Selection 策略

查看日志中的 Selection 信息（前 10 次迭代）。

### 3. 检查新分支的 Q 值

如果新分支的 Q 值很低，说明它们失败了，UCT/PUCT 不会再选择它们。

## 预期行为

**正常情况**：
- 前几次迭代：扩展黄金路径的各个节点
- 中期：开始探索新分支
- 后期：在高 Q 值的区域密集探索

**异常情况**（当前）：
- 只扩展了一次
- 没有探索新分支
- 树大小几乎不增长

## 建议

1. **增大 c_puct**：从 1.414 增加到 2.0 或 3.0
2. **使用 epsilon-greedy**：强制探索
3. **检查日志**：看 Selection 是否总是选择相同的路径
4. **检查新分支的 reward**：看新分支是否都失败了

---

## 快速修复

修改 `run_qwen_alfworld_sft.sh`：

```bash
# 修改前
C_PUCT=1.414
SELECTION_STRATEGY="puct"

# 修改后
C_PUCT=3.0  # 增加探索
SELECTION_STRATEGY="epsilon_greedy"
EPSILON=0.2
```

或者保持 PUCT，但增大 c_puct：

```bash
C_PUCT=5.0  # 大幅增加探索
SELECTION_STRATEGY="puct"
```
