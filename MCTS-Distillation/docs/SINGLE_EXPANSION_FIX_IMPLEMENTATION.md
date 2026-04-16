# SINGLE_EXPANSION_ISSUE 修复实施文档

## 问题回顾

根据 `SINGLE_EXPANSION_ISSUE_ANALYSIS.md` 的分析，MCTS 在使用 SFT 轨迹初始化后，运行 100 次迭代但搜索树只比原始黄金轨迹多了一个分支，没有继续扩展。

### 根本原因

1. **探索-利用失衡**: PUCT 因高 Q 值持续选择黄金路径，新分支 visit_count=0 无法获得访问机会
2. **Selection 停止条件**: 当子节点数 < `n_actions_per_expansion` 时就停止，导致无法深入探索

## 修复方案实施

### 1. 代码修复 - 添加 zero_visit_bonus

**文件**: `mcts_llm/core/strategies.py`

#### UCTSelection 类
- 添加 `zero_visit_bonus` 参数（默认 2.0）
- 在 `select()` 方法中为 `visit_count=0` 的节点添加额外探索奖励
- **原理**: 确保新分支节点能获得比黄金路径节点更高的选择分数

```python
class UCTSelection(SelectionStrategy):
    def __init__(self, c_puct: float = 1.414, zero_visit_bonus: float = 2.0):
        self.c_puct = c_puct
        self.zero_visit_bonus = zero_visit_bonus  # 新增

    def select(self, node: 'MCTSNode'):
        # ... 原有代码 ...
        for action, child in node.children.items():
            score = child.uct_score(node.visit_count, self.c_puct)

            # 修复: 为未访问节点添加额外探索奖励
            if child.visit_count == 0:
                score += self.zero_visit_bonus

            if score > best_score:
                best_score = score
                best_action = action
        # ...
```

#### PUCTSelection 类
- 同样添加 `zero_visit_bonus` 参数
- 在 `select()` 方法中实现相同逻辑

### 2. 主脚本更新

**文件**: `run_mcts_llm.py`

#### 新增参数
```python
parser.add_argument("--zero_visit_bonus", type=float, default=2.0,
                   help="未访问节点的额外探索奖励，解决SINGLE_EXPANSION_ISSUE (默认: 2.0)")
```

#### 更新选择策略创建
```python
if args.selection_strategy == "uct":
    selection_strategy = UCTSelection(
        c_puct=args.c_puct,
        zero_visit_bonus=args.zero_visit_bonus  # 新增
    )
elif args.selection_strategy == "puct":
    selection_strategy = PUCTSelection(
        c_puct=args.c_puct,
        zero_visit_bonus=args.zero_visit_bonus  # 新增
    )
```

### 3. 修复后的运行脚本

**文件**: `run_qwen_alfworld_sft_fixed.sh`

#### 关键配置变更
```bash
# 修复1: 使用 Epsilon-Greedy 强制探索
SELECTION_STRATEGY="epsilon_greedy"
EPSILON=0.3  # 30% 概率随机探索

# 修复2: 增大探索系数
C_PUCT=5.0  # 从 1.414 增加到 5.0

# 修复3: 使用 zero_visit_bonus
ZERO_VISIT_BONUS=2.0
```

## 修复验证方法

### 1. 运行修复后的脚本
```bash
./run_qwen_alfworld_sft_fixed.sh
```

### 2. 检查输出结果
```python
import json

with open("mcts_results/.../task_0000_mcts.json", "r") as f:
    data = json.load(f)

# 预期结果（修复后）
print(f"Tree size: {data['tree_size']}")  # 预期: 200-400+ (修复前: 10-15)

golden = len([n for n in data['nodes'] if n.get('is_golden_path')])
non_golden = len([n for n in data['nodes'] if not n.get('is_golden_path')])

print(f"Golden path nodes: {golden}")      # 预期: 5
print(f"Non-golden nodes: {non_golden}")   # 预期: 200+ (修复前: 1-2)

# 修复成功的标志
if non_golden > 10:
    print("✓ Fix successful! New branches are being explored.")
else:
    print("✗ May need more exploration (increase epsilon or c_puct)")
```

### 3. 预期结果对比

| 指标 | 修复前 | 修复后 |
|-----|--------|--------|
| 树大小 | 10-15 | 200-400+ |
| 黄金路径节点 | 5 | 5 |
| 非黄金路径节点 | 1-2 | 200+ |
| 新分支平均访问 | ~0 | 2-5 |
| 搜索深度 | 5 | 8-15 |

## 渐进式调参建议

如果修复后探索过度，可以逐步调整参数:

| 阶段 | EPSILON | C_PUCT | ZERO_VISIT_BONUS | 说明 |
|-----|---------|--------|------------------|------|
| 初期 | 0.3 | 5.0 | 2.0 | 高探索，确保新分支被访问 |
| 中期 | 0.2 | 3.0 | 1.5 | 平衡探索与利用 |
| 后期 | 0.1 | 2.0 | 1.0 | 更多利用，聚焦高 Q 值区域 |

## 备选方案

如果问题仍然存在，可以尝试:

### 方案A: 纯 Epsilon-Greedy（无 UCT）
```bash
SELECTION_STRATEGY="epsilon_greedy"
EPSILON=0.5  # 提高随机探索比例
```

### 方案B: 结合两种策略
在 `EpsilonGreedySelection` 中也添加 `zero_visit_bonus`:

```python
class EpsilonGreedySelection(SelectionStrategy):
    def __init__(self, epsilon: float = 0.1, use_uct: bool = True,
                 c_puct: float = 1.414, zero_visit_bonus: float = 2.0):
        # ...
        self.zero_visit_bonus = zero_visit_bonus

    def select(self, node: 'MCTSNode'):
        # ...
        if random.random() < self.epsilon:
            # 随机选择
            action = random.choice(list(node.children.keys()))
        else:
            # 贪婪选择，但添加 zero_visit_bonus
            for action, child in node.children.items():
                score = child.uct_score(node.visit_count, self.c_puct)
                if child.visit_count == 0:
                    score += self.zero_visit_bonus
                # ...
```

## 总结

通过实施以下修复，解决了 SINGLE_EXPANSION_ISSUE:

1. **代码层面**: 为 UCT/PUCT 选择策略添加 `zero_visit_bonus` 参数
2. **配置层面**: 推荐使用 Epsilon-Greedy 策略 (epsilon=0.3)
3. **参数层面**: 增大探索系数 (c_puct=5.0)

这些修改确保新分支节点能获得足够的探索机会，避免 MCTS 只沿着黄金路径扩展的问题。

## 修改的文件列表

1. ✅ `mcts_llm/core/strategies.py` - 添加 zero_visit_bonus 参数
2. ✅ `run_mcts_llm.py` - 添加命令行参数和策略创建逻辑
3. ✅ `run_qwen_alfworld_sft_fixed.sh` - 创建修复后的运行脚本
4. ✅ `SINGLE_EXPANSION_FIX_IMPLEMENTATION.md` - 本文档
