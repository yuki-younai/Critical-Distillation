# SFT-MCTS 框架完整修复总结

## 修复的问题

### 1. ✅ SFT 轨迹提取不完整

**问题**：最后一个动作（执行后会得到奖励的动作）没有对应的 observation，被跳过了。

**修复**：
- 文件：`run_mcts_llm.py:extract_sft_trajectory`
- 文件：`test_sft_fix.py:extract_sft_trajectory`
- 修改：对于没有对应 observation 的最后一个动作，使用空字符串作为占位符

**结果**：轨迹从 3 步增加到 4 步，包含完整的动作序列。

---

### 2. ✅ 无法获得最终奖励

**问题**：SFT 轨迹构建后，最后一个节点的 reward = 0，done = False。

**原因**：与问题 1 相同，最后一个动作被跳过。

**修复**：修复问题 1 后自动解决。

**结果**：最后一个节点 reward = 1.0，done = True。

---

### 3. ✅ 动作显示不一致

**问题**：节点的 `action` 字段显示的是解析后的动作，不是完整的 SFT 动作。

**修复**：
- 文件：`run_mcts_llm.py:collect_mcts_tree_data`
- 修改：添加 `full_action` 和 `parsed_action` 字段

**结果**：
- `action`: 解析后的动作（用于执行）
- `raw_action`: 完整的 GPT 回复（包含 Thought）
- `full_action`: 黄金路径显示完整动作
- `parsed_action`: 明确标记为解析后的动作

---

### 4. ✅ 黄金路径节点 visit_count = 0

**问题**：SFT 构建的黄金路径节点 visit_count = 0，导致第一次被选中时不能扩展。

**修复**：
- 文件：`mcts_llm/core/searcher.py:_build_tree_from_sft`
- 修改：设置 `child.visit_count = 1`

**结果**：黄金路径节点在第一次被选中时就可以扩展。

---

### 5. ✅ 扩展条件过于严格

**问题**：扩展条件要求 `visit_count > 0`，导致第一次访问的节点不能扩展。

**修复**：
- 文件：`mcts_llm/core/searcher.py:search`
- 修改：移除 `visit_count > 0` 的限制，改为 `if not leaf.is_terminal:`

**结果**：所有非终止的叶子节点都可以扩展。

---

### 6. ✅ Selection 总是选择到终止节点

**问题**：黄金路径的中间节点不是叶子（有子节点），Selection 会一直遍历到终止节点，无法在中间节点扩展。

**修复**：
- 文件：`mcts_llm/core/searcher.py:_select`
- 修改：在节点的子节点数 < `n_actions_per_expansion` 时停止选择

**结果**：MCTS 可以在黄金路径的中间节点进行扩展，实现分支探索。

---

### 7. ✅ 除零错误

**问题**：当 `n_simulations = 0` 时，计算平均迭代时间会除零。

**修复**：
- 文件：`mcts_llm/core/searcher.py:search`
- 修改：添加条件检查 `if self.config.n_simulations > 0 else 0`

**结果**：避免除零错误。

---

### 8. ✅ 调试日志不足

**问题**：无法诊断 MCTS 搜索过程中的问题。

**修复**：
- 文件：`mcts_llm/core/searcher.py`
- 修改：添加详细的调试日志
  - 观察对比（SFT 数据 vs 实际执行）
  - 每步的 reward、done 状态
  - Selection 选择的节点信息
  - Expansion 检查信息

**结果**：可以清楚地看到 MCTS 搜索过程。

---

## 修改的文件

1. `mcts_llm/core/searcher.py` - MCTS 搜索器
   - `_build_tree_from_sft`: 设置 visit_count，添加调试日志
   - `search`: 修改扩展条件，添加调试日志，修复除零错误
   - `_select`: 修改选择逻辑，在子节点数不足时停止
   - `_expand`: 添加调试日志

2. `run_mcts_llm.py` - 主入口脚本
   - `extract_sft_trajectory`: 添加最后一个动作的处理
   - `collect_mcts_tree_data`: 添加 `full_action` 和 `parsed_action` 字段

3. `test_sft_fix.py` - 测试脚本
   - `extract_sft_trajectory`: 添加最后一个动作的处理
   - 使用 MockModel 避免 API 依赖

---

## 验证步骤

### 1. 启动 AlfWorld 服务器

```bash
alfworld --host 0.0.0.0 --port 36003
```

### 2. 运行测试脚本

```bash
python test_sft_fix.py --n_samples 1 --verbose
```

**预期输出**：
```
[*] Building tree from SFT trajectory (4 steps)
  Step 1: action='go to desk 1', reward=0.00, done=False, ...
  Step 2: action='take alarmclock 1 from desk 1', reward=0.00, done=False, ...
  Step 3: action='go to dresser 1', reward=0.00, done=False, ...
  Step 4: action='use desklamp 1', reward=1.00, done=True, ...
  [+] SFT trajectory completed successfully at step 4, final_reward=1.00
[+] Built tree with 5 nodes, depth 4

[Iter 1] Selected leaf:
  - is_terminal: True
  - Skipped expansion (terminal node)

[Iter 2] Selected leaf:
  - is_terminal: False
  - children: 1
  - Attempting expansion...
  - Expansion check: existing_children=1, n_actions_per_expansion=3, n_needed=2
  Expanded node: requested=2, generated=2, new_children=2, total_children=3

...

✓ SUCCESS: Final reward = 1.00
✓ Trajectory completed successfully!
```

### 3. 运行完整 MCTS

```bash
./run_qwen_alfworld_sft.sh
```

**预期日志**：
```
[*] Building tree from SFT trajectory (4 steps)
  ...
  [+] SFT trajectory completed successfully at step 4, final_reward=1.00
[+] Built tree with 5 nodes, depth 4

  MCTS Iter 10/100, time=0.123s, tree_size=35
  MCTS Iter 20/100, time=0.115s, tree_size=65
  MCTS Iter 50/100, time=0.118s, tree_size=156
  MCTS Iter 100/100, time=0.120s, tree_size=305

[Search completed]
  Tree size: 305
  Tree depth: 12
  Root visits: 100
```

### 4. 检查输出数据

```python
import json

with open("mcts_results/task_0000_mcts.json", "r") as f:
    data = json.load(f)

print(f"Tree size: {data['tree_size']}")
print(f"Golden path nodes: {len(data['golden_path_ids'])}")
print(f"Non-golden nodes: {data['tree_size'] - len(data['golden_path_ids'])}")

# 检查黄金路径
golden_nodes = [n for n in data["nodes"] if n["is_golden_path"]]
print(f"\nGolden path:")
for node in golden_nodes:
    print(f"  - {node['node_id']}: {node['full_action'][:50]}... "
          f"reward={node['reward']}, done={node['is_terminal']}")

# 检查非黄金路径节点
non_golden = [n for n in data["nodes"] if not n["is_golden_path"]]
print(f"\nNon-golden path nodes: {len(non_golden)}")
```

---

## 文档

1. `SFT_ISSUE_ANALYSIS.md` - 初始问题分析
2. `SFT_FIX_SUMMARY.md` - 第一轮修复总结
3. `SFT_EXTRACTION_FIX.md` - 轨迹提取修复
4. `MCTS_NO_EXPANSION_ANALYSIS.md` - 不扩展问题分析
5. `MCTS_EXPANSION_FIX.md` - 扩展问题修复
6. `MCTS_BRANCH_EXPANSION_FIX.md` - 分支扩展修复
7. `FINAL_FIX_SUMMARY.md` - 完整修复总结（本文档）

---

## 核心改进

### 修复前的问题

1. SFT 轨迹不完整（缺少最后一个动作）
2. 无法获得最终奖励
3. 黄金路径节点不能扩展（visit_count = 0）
4. Selection 总是选择到终止节点
5. 无法进行分支探索

### 修复后的效果

1. ✅ SFT 轨迹完整（包含所有动作）
2. ✅ 可以获得最终奖励（reward = 1.0）
3. ✅ 黄金路径节点可以扩展（visit_count = 1）
4. ✅ Selection 在子节点数不足时停止
5. ✅ 可以在黄金路径周围进行分支探索

### SFT-MCTS 的核心功能

**在黄金路径周围进行探索**：
- 使用专家轨迹（SFT）初始化搜索树
- 在黄金路径的每个节点周围生成替代动作
- 通过 MCTS 探索这些替代路径
- 收集完整的搜索树数据用于蒸馏

---

## 总结

通过 8 个关键修复，SFT-MCTS 框架现在可以：
1. 正确提取和构建 SFT 轨迹
2. 获得最终奖励
3. 在黄金路径周围进行分支探索
4. 收集完整的搜索树数据

框架已经可以正常工作，可以用于收集高质量的训练数据进行 Agent 蒸馏。
