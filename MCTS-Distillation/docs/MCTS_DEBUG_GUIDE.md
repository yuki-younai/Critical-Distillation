# MCTS 扩展问题诊断指南

## 当前状态

代码已经回滚到原始逻辑，但添加了详细的调试日志。主要修改：

1. **扩展日志** (`_expand` 方法):
   - 显示已有子节点动作
   - 显示 LLM 生成的动作
   - 显示哪些动作因为重复被跳过
   - 如果所有动作都重复，显示警告

2. **诊断脚本** (`diagnose_mcts.py`):
   - 分析 MCTS 结果文件
   - 显示节点分布（黄金路径 vs 非黄金路径）
   - 诊断扩展问题

## 如何诊断问题

### 步骤 1: 运行 MCTS 并收集日志

```bash
# 运行修复后的脚本（已添加详细日志）
./run_qwen_alfworld_sft_fixed.sh
```

### 步骤 2: 检查扩展日志

在输出日志中查找以下内容：

**正常的扩展日志:**
```
[Iter 1] Selected leaf:
  - is_leaf: False
  - is_terminal: False
  - children: 1
  - Attempting expansion...
    - Existing children actions: ['go to desk 1']
    - Generated actions: ['go to desk 1', 'go to drawer 1', 'go to bed 1']
    - Skipping duplicate action: 'go to desk 1'
  Expanded node: requested=2, generated=3, duplicates_skipped=1, new_children=2, total_children=3
```

**异常的扩展日志（动作全部重复）:**
```
[Iter 1] Selected leaf:
  - is_leaf: False
  - children: 1
  - Attempting expansion...
    - Existing children actions: ['go to desk 1']
    - Generated actions: ['go to desk 1', 'go to desk 1', 'go to desk 1']
    - Skipping duplicate action: 'go to desk 1'
    - Skipping duplicate action: 'go to desk 1'
    - Skipping duplicate action: 'go to desk 1'
  Expanded node: requested=2, generated=3, duplicates_skipped=3, new_children=0, total_children=1
    WARNING: All generated actions were duplicates of existing children!
```

### 步骤 3: 运行诊断脚本

```bash
# 分析最新的结果文件
python diagnose_mcts.py

# 或指定特定文件
python diagnose_mcts.py mcts_results/.../task_0000_mcts.json
```

## 常见问题及解决方案

### 问题 1: 所有生成的动作都是重复的

**症状:**
- 日志显示 `duplicates_skipped=N`, `new_children=0`
- 警告 "All generated actions were duplicates"

**原因:**
- LLM 倾向于生成与黄金路径相同的动作
- 温度参数太低，缺乏多样性

**解决方案:**
```bash
# 增加温度参数，提高动作多样性
python run_mcts_llm.py ... --temperature 1.0
```

### 问题 2: 非黄金路径节点访问数为 0

**症状:**
- 诊断脚本显示非黄金路径节点的 `visits=0`
- 树大小只有 5-10 个节点

**原因:**
- PUCT/UCT 没有选择新节点
- 探索系数太小

**解决方案:**
```bash
# 增大探索系数
python run_mcts_llm.py ... --c_puct 5.0

# 或使用 epsilon_greedy 强制探索
python run_mcts_llm.py ... --selection_strategy epsilon_greedy --epsilon 0.3
```

### 问题 3: 完全没有扩展（非黄金路径节点数为 0）

**症状:**
- 诊断脚本显示 "没有非黄金路径节点"
- 树大小等于黄金路径长度

**原因:**
- 扩展失败（LLM API 错误）
- 动作解析失败
- 所有生成的动作都重复

**检查方法:**
1. 检查日志中是否有错误信息
2. 检查扩展日志是否显示生成了动作
3. 检查动作解析是否成功

## 调试检查清单

- [ ] 开启 verbose 模式 (`--verbose`)
- [ ] 检查扩展日志，确认动作生成和重复情况
- [ ] 运行诊断脚本，检查节点分布
- [ ] 检查非黄金路径节点的访问数
- [ ] 如果动作重复，增加温度参数
- [ ] 如果访问数低，增大探索系数或使用 epsilon_greedy

## 关键日志位置

在 MCTS 输出日志中查找以下关键字：

1. `"Attempting expansion"` - 扩展开始
2. `"Existing children actions"` - 已有子节点
3. `"Generated actions"` - 生成的动作
4. `"Skipping duplicate"` - 重复动作被跳过
5. `"Expanded node"` - 扩展统计
6. `"WARNING: All generated actions were duplicates"` - 严重问题

## 预期结果

修复成功后的预期输出：

```
[基本信息]
  树大小: 200+ 节点
  树深度: 8-12

[节点分布]
  总节点: 250
  黄金路径节点: 5
  非黄金路径节点: 245

[问题诊断]
  ✅ 扩展正常: 245 个非黄金路径节点
```
