# SFT 轨迹构建问题修复总结

## 修复内容

### 1. 增强调试日志（searcher.py）

**位置**：`mcts_llm/core/searcher.py:_build_tree_from_sft`

**修改内容**：
- 添加了观察对比逻辑，检测 SFT 数据中的观察与实际执行的观察是否一致
- 增强了日志输出，显示 reward 和 done 状态
- 在终止时显示最终奖励

**关键改进**：
```python
# 调试：对比 SFT 数据中的观察和实际执行的观察
if self.verbose:
    obs_match = (next_obs.strip() == actual_next_obs.strip())
    if not obs_match:
        print(f"  [WARNING] Step {i+1}: Observation mismatch!")
        print(f"    SFT obs (first 100 chars): {next_obs[:100]}")
        print(f"    Actual obs (first 100 chars): {actual_next_obs[:100]}")
        # 检查是否只是空白字符差异
        if next_obs.replace(' ', '').replace('\n', '') == actual_next_obs.replace(' ', '').replace('\n', ''):
            print(f"    -> Only whitespace difference, continuing...")
        else:
            print(f"    -> Content difference detected!")
```

**日志改进**：
```python
# 之前
print(f"  Step {i+1}: parsed_action='{parsed_action[:50]}...', "
      f"log_prob={log_prob:.4f}, entropy={entropy:.4f}, prior={prior:.4f}, done={done}")

# 之后
print(f"  Step {i+1}: action='{parsed_action[:50]}...', "
      f"reward={reward:.2f}, done={done}, "
      f"log_prob={log_prob:.4f}, entropy={entropy:.4f}, prior={prior:.4f}")
```

### 2. 改进数据收集（run_mcts_llm.py）

**位置**：`run_mcts_llm.py:collect_mcts_tree_data`

**修改内容**：
- 添加了 `full_action` 字段，用于黄金路径显示完整动作
- 添加了 `parsed_action` 字段，明确标记为解析后的动作
- 保留了原有的 `action` 和 `raw_action` 字段以保持兼容性

**字段说明**：
```python
node_data = {
    "action": node.action,              # 解析后的动作（用于执行）
    "raw_action": node.raw_action,      # 完整的 GPT 回复（包含 Thought）
    "full_action": node.raw_action if node.is_golden_path else node.action,  # 黄金路径显示完整动作
    "parsed_action": node.action,       # 明确标记为解析后的动作
    ...
}
```

**使用建议**：
- 查看黄金路径的完整动作：使用 `full_action` 或 `raw_action`
- 查看实际执行的动作：使用 `action` 或 `parsed_action`
- 在可视化时，黄金路径节点应该显示 `full_action`

### 3. 创建测试脚本（test_sft_fix.py）

**位置**：`ExpDistillation/test_sft_fix.py`

**功能**：
- 测试 SFT 轨迹构建是否能获得最终奖励
- 验证动作格式是否正确
- 检查黄金路径的完整性

**使用方法**：
```bash
# 测试前 3 个样本
python test_sft_fix.py --n_samples 3 --verbose

# 测试更多样本
python test_sft_fix.py --n_samples 10
```

## 问题诊断

### 问题 1：无法获得最终奖励

**可能的原因**：

1. **动作格式不一致**
   - SFT 数据收集时使用的动作格式与当前执行的格式不同
   - `parse_action` + `step` 的组合可能产生不同的格式

2. **环境状态不一致**
   - `cloned_env` 的状态可能与 SFT 数据收集时的环境状态不同
   - 环境的 `clone()` 方法可能没有正确复制所有状态

3. **观察不匹配**
   - SFT 数据中的 `next_obs` 与实际执行后的 `actual_next_obs` 不一致
   - 这会导致后续动作基于错误的状态

**诊断方法**：

运行修复后的代码，查看日志中的警告信息：
```
[WARNING] Step X: Observation mismatch!
  SFT obs (first 100 chars): ...
  Actual obs (first 100 chars): ...
```

如果出现这个警告，说明动作执行的结果与 SFT 数据不一致。

### 问题 2：动作显示不一致

**原因**：
- 节点的 `action` 字段存储的是解析后的纯动作
- 节点的 `raw_action` 字段存储的是完整的 GPT 回复

**解决方案**：
- 使用 `full_action` 或 `raw_action` 字段查看完整动作
- 使用 `parsed_action` 或 `action` 字段查看执行的动作

## 验证步骤

### 1. 运行测试脚本

```bash
cd ExpDistillation
python test_sft_fix.py --n_samples 5 --verbose
```

**预期结果**：
- 所有测试样本都应该成功获得最终奖励
- 日志中应该显示 `✓ SUCCESS: Final reward = 1.00`

### 2. 运行完整的 MCTS 搜索

```bash
cd ExpDistillation
./run_qwen_alfworld_sft.sh
```

**检查日志**：
- 查看是否有 `[WARNING] Observation mismatch!` 警告
- 查看 SFT 轨迹是否成功完成：`[+] SFT trajectory completed successfully`
- 查看最终奖励：`final_reward=1.00`

### 3. 检查输出数据

```python
import json

# 加载结果
with open("mcts_results/task_0000_mcts.json", "r") as f:
    data = json.load(f)

# 检查黄金路径节点
golden_nodes = [n for n in data["nodes"] if n["is_golden_path"]]
print(f"Golden path nodes: {len(golden_nodes)}")

# 检查最后一个黄金路径节点
last_golden = golden_nodes[-1]
print(f"Last golden node:")
print(f"  full_action: {last_golden['full_action'][:100]}")
print(f"  parsed_action: {last_golden['parsed_action']}")
print(f"  reward: {last_golden['reward']}")
print(f"  is_terminal: {last_golden['is_terminal']}")
print(f"  is_success: {last_golden['is_success']}")
```

## 如果问题仍然存在

### 进一步调试

1. **对比 test_gold_trajectories.py 的执行**

```bash
# 运行成功的测试
python test_gold_trajectories.py --max_samples 1 --verbose

# 对比输出，查看动作格式和奖励
```

2. **检查环境的 step 方法**

在 `alfworld_env.py:step` 方法中添加调试日志：
```python
def step(self, action: str) -> Tuple[str, float, bool, Dict]:
    raw_action = action

    # 调试
    print(f"[DEBUG] step() input: {action[:100]}")

    if not action.startswith("Action:"):
        action = f"Action: {action}"

    print(f"[DEBUG] step() after prefix: {action[:100]}")

    step_output = self.client.step(action)

    print(f"[DEBUG] step() result: reward={step_output.reward}, done={step_output.done}")

    ...
```

3. **检查环境的 clone 方法**

确保 `clone()` 方法正确复制了环境状态：
```python
def clone(self):
    # 确保克隆的环境与原环境状态一致
    cloned = AlfWorldEnvWrapper(self.config)
    cloned._initialized = True
    cloned.client = self.client  # 共享客户端
    cloned.current_game_idx = self.current_game_idx
    cloned.current_obs = self.current_obs
    # ... 复制其他状态
    return cloned
```

4. **直接对比动作执行**

创建一个脚本，直接对比两种执行方式：
```python
# 方式 1：test_gold_trajectories.py 的方式
action = parse_action_from_response(full_action)
obs1, reward1, done1, _ = env.step(action)

# 方式 2：_build_tree_from_sft 的方式
parsed_action = env.parse_action(full_action)
obs2, reward2, done2, _ = cloned_env.step(parsed_action)

# 对比
print(f"Method 1: reward={reward1}, done={done1}")
print(f"Method 2: reward={reward2}, done={done2}")
print(f"Obs match: {obs1 == obs2}")
```

## 相关文件

- `mcts_llm/core/searcher.py` - MCTS 搜索器（已修改）
- `run_mcts_llm.py` - 主入口脚本（已修改）
- `test_sft_fix.py` - 测试脚本（新增）
- `SFT_ISSUE_ANALYSIS.md` - 问题分析文档
- `test_gold_trajectories.py` - 参考实现（成功案例）

## 总结

修复主要集中在两个方面：

1. **增强调试能力**：添加详细的日志输出，帮助诊断问题
2. **改进数据收集**：明确区分不同类型的动作字段

如果修复后仍然无法获得奖励，说明问题可能在于：
- 环境的 `step` 方法的动作格式处理
- 环境的 `clone` 方法的状态复制
- SFT 数据本身与当前环境的不兼容

需要进一步调试来定位具体原因。
