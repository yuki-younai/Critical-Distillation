# MCTS 扩展问题修复总结

## 问题

SFT 轨迹构建成功后，MCTS 迭代过程中不会进行任何扩展。

## 根本原因

1. **SFT 构建的黄金路径节点 visit_count = 0**
   - 所有黄金路径节点初始化时 `visit_count = 0`

2. **扩展条件过于严格**
   ```python
   if not leaf.is_terminal and leaf.visit_count > 0:
   ```
   - 要求 `visit_count > 0` 才能扩展
   - 黄金路径节点第一次被选中时不满足条件

3. **Selection 总是选择黄金路径**
   - 黄金路径是唯一的路径（初始时）
   - 经过一次 Backup 后，黄金路径节点的 visit_count 增加
   - UCT/PUCT 倾向于选择高访问次数的节点
   - 最终总是到达终止节点，无法扩展

## 修复方案

### 修改 1：初始化黄金路径节点的 visit_count

**位置**：`mcts_llm/core/searcher.py:_build_tree_from_sft`

**修改**：
```python
child.visit_count = 1  # 标记为已访问，使其可以在 MCTS 中被扩展
```

**原因**：
- 黄金路径节点确实被"访问"过（通过 SFT 数据）
- 设置 `visit_count = 1` 使其在第一次被选中时就可以扩展
- 符合 SFT-MCTS 的设计目标：在黄金路径周围探索

### 修改 2：放宽扩展条件

**位置**：`mcts_llm/core/searcher.py:search`

**修改前**：
```python
if not leaf.is_terminal and leaf.visit_count > 0:
    self._expand(leaf, i + 1)
```

**修改后**：
```python
if not leaf.is_terminal:
    # 非终止的叶子节点都可以扩展
    self._expand(leaf, i + 1)
```

**原因**：
- 移除 `visit_count > 0` 的限制
- 所有非终止的叶子节点都应该被扩展
- 更符合直觉和 SFT-MCTS 的设计

## 预期效果

### 修复前

```
MCTS 迭代 1:
  Selection: root -> node1 -> node2 -> node3 -> node4 (终止)
  Expansion: 不扩展（is_terminal=True）
  Backup: 所有节点 visit_count +1

MCTS 迭代 2:
  Selection: root -> node1 -> node2 -> node3 -> node4 (终止)
  Expansion: 不扩展（is_terminal=True）
  Backup: 所有节点 visit_count +1

...（重复）

结果：树大小 = 5（只有黄金路径）
```

### 修复后

```
MCTS 迭代 1:
  Selection: root -> node1 -> node2 -> node3 -> node4 (终止)
  Expansion: 不扩展（is_terminal=True）
  Backup: 所有节点 visit_count +1

MCTS 迭代 2:
  Selection: root -> node1 (叶子，visit_count=1)
  Expansion: 扩展 node1，生成 3 个新子节点
  Evaluation: 评估第一个新子节点
  Backup: 更新路径

MCTS 迭代 3:
  Selection: root -> node1 -> new_child1 (叶子)
  Expansion: 扩展 new_child1
  ...

结果：树大小 > 5（黄金路径 + 探索分支）
```

## 验证步骤

### 1. 运行测试脚本

```bash
python test_sft_fix.py --n_samples 1 --verbose
```

**检查点**：
- [ ] 黄金路径构建成功
- [ ] 黄金路径节点的 visit_count 初始值为 1
- [ ] MCTS 迭代时显示 "Expanded node" 信息
- [ ] 最终树的大小 > 黄金路径节点数

### 2. 运行完整 MCTS

```bash
./run_qwen_alfworld_sft.sh
```

**检查日志**：
```
[*] Building tree from SFT trajectory (4 steps)
  Step 1: action='go to desk 1', reward=0.00, done=False, ...
  Step 2: action='take alarmclock 1 from desk 1', reward=0.00, done=False, ...
  Step 3: action='go to dresser 1', reward=0.00, done=False, ...
  Step 4: action='use desklamp 1', reward=1.00, done=True, ...
  [+] SFT trajectory completed successfully at step 4, final_reward=1.00
[+] Built tree with 5 nodes, depth 4

  MCTS Iter 10/100, time=0.123s, tree_size=25  ← 树在增长
  MCTS Iter 20/100, time=0.115s, tree_size=45
  ...
  MCTS Iter 100/100, time=0.118s, tree_size=156

[Search completed]
  Tree size: 156  ← 远大于 5
  Tree depth: 8
  Root visits: 100
```

### 3. 检查输出数据

```python
import json

with open("mcts_results/task_0000_mcts.json", "r") as f:
    data = json.load(f)

print(f"Tree size: {data['tree_size']}")
print(f"Golden path nodes: {len(data['golden_path_ids'])}")
print(f"Non-golden nodes: {data['tree_size'] - len(data['golden_path_ids'])}")

# 检查是否有非黄金路径的节点
non_golden = [n for n in data["nodes"] if not n["is_golden_path"]]
print(f"Non-golden path nodes: {len(non_golden)}")
```

**预期结果**：
- `tree_size` > 黄金路径节点数
- 存在非黄金路径的节点

## 相关文件

- `mcts_llm/core/searcher.py` - MCTS 搜索器（已修改）
- `MCTS_NO_EXPANSION_ANALYSIS.md` - 详细问题分析
- `test_sft_fix.py` - 测试脚本

## 总结

通过两个简单的修改：
1. 初始化黄金路径节点的 `visit_count = 1`
2. 移除扩展条件中的 `visit_count > 0` 限制

解决了 MCTS 不扩展的问题，使得搜索可以在黄金路径周围进行探索，符合 SFT-MCTS 的设计目标。
