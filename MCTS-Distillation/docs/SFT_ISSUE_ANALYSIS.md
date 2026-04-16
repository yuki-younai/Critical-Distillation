# SFT 轨迹构建问题分析报告

## 问题概述

1. **问题 1**：`run_qwen_alfworld_sft.sh` 中构建 SFT 轨迹时无法获得最终奖励
2. **问题 2**：SFT 构建节点后的动作和 SFT 数据里不一样

## 根本原因分析

### 问题 1：无法获得最终奖励

**代码路径**：`mcts_llm/core/searcher.py:_build_tree_from_sft` (line 449)

```python
# 当前实现
parsed_action = self.env.parse_action(full_action)  # 提取纯动作
actual_next_obs, reward, done, info = cloned_env.step(parsed_action)  # 执行
```

**问题分析**：

1. **SFT 数据格式**：
   ```
   full_action = "Thought: I need to find the alarm clock.\nAction: go to countertop 1"
   ```

2. **parse_action 提取**（alfworld_env.py:289）：
   ```python
   action_match = re.search(r'[Aa]ction:\s*(.+?)(?:\n|$)', text)
   # 结果: parsed_action = "go to countertop 1"
   ```

3. **step 方法处理**（alfworld_env.py:237-238）：
   ```python
   if not action.startswith("Action:"):
       action = f"Action: {action}"
   # 结果: action = "Action: go to countertop 1"
   ```

4. **问题**：
   - SFT 数据收集时，环境可能接收的是完整的 `full_action` 或不同格式
   - 当前实现先 parse 再加前缀，可能导致格式不一致
   - 格式不一致导致环境无法正确识别动作，返回错误的 reward/done

**对比 test_gold_trajectories.py**（成功案例）：

```python
# test_gold_trajectories.py:33-42
def parse_action_from_response(response: str) -> Optional[str]:
    match = re.search(r'Action:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if match:
        action = match.group(1).strip()
        return action
    return None

# test_gold_trajectories.py:107
obs, reward, done, info = env.step(action)  # 直接使用提取的动作
```

**为什么 test_gold_trajectories.py 能成功**：
- 它的 `parse_action_from_response` 与 `alfworld_env.parse_action` 逻辑相同
- 它直接调用 `env.step(action)`，与 SFT 数据收集时的流程一致
- 没有额外的格式转换步骤

### 问题 2：动作显示不一致

**代码路径**：`mcts_llm/core/searcher.py:_build_tree_from_sft` (line 455-457)

```python
child = current.add_child(
    action=parsed_action,      # "go to countertop 1"
    raw_action=full_action,    # "Thought: ...\nAction: go to countertop 1"
    ...
)
```

**数据收集路径**：`run_mcts_llm.py:collect_mcts_tree_data` (line 148)

```python
node_data = {
    "action": node.action,      # 使用 parsed_action
    "raw_action": node.raw_action,  # 使用 full_action
    ...
}
```

**问题**：
- 节点的 `action` 字段存储的是解析后的纯动作
- 节点的 `raw_action` 字段存储的是完整的 GPT 回复
- 如果你期望看到完整的 SFT 动作（包含 Thought），应该查看 `raw_action` 而不是 `action`

## 解决方案

### 方案 A：修复动作执行逻辑（推荐）

**目标**：确保 `_build_tree_from_sft` 中的动作执行方式与 SFT 数据收集时一致

**修改位置**：`mcts_llm/core/searcher.py:_build_tree_from_sft`

**选项 1：检查并修复 step 方法的前缀逻辑**

```python
# 在 alfworld_env.py:step 方法中
def step(self, action: str) -> Tuple[str, float, bool, Dict]:
    # 保存原始动作
    raw_action = action

    # 只有在动作不包含 "Action:" 时才添加前缀
    # 确保这个逻辑与 SFT 数据收集时一致
    if not action.startswith("Action:"):
        action = f"Action: {action}"

    # 执行动作
    step_output = self.client.step(action)
    ...
```

**选项 2：使用环境的 clone 方法确保状态一致**

检查 `cloned_env = self.env.clone()` 是否正确克隆了环境状态。

**选项 3：添加调试日志**

在 `_build_tree_from_sft` 中添加详细日志：

```python
if self.verbose:
    print(f"  [DEBUG] full_action: {full_action[:100]}")
    print(f"  [DEBUG] parsed_action: {parsed_action}")
    print(f"  [DEBUG] reward: {reward}, done: {done}")
    print(f"  [DEBUG] expected_obs: {next_obs[:100]}")
    print(f"  [DEBUG] actual_obs: {actual_next_obs[:100]}")
```

### 方案 B：修复动作显示

**目标**：在输出中显示完整的 SFT 动作

**修改位置**：`run_mcts_llm.py:collect_mcts_tree_data` (line 148)

```python
node_data = {
    "action": node.raw_action if node.is_golden_path else node.action,  # 黄金路径显示完整动作
    "parsed_action": node.action,  # 解析后的动作
    "raw_action": node.raw_action,  # 完整的 GPT 回复
    ...
}
```

或者在可视化时使用 `raw_action` 字段。

## 验证步骤

### 1. 验证动作格式一致性

运行以下测试脚本：

```python
# test_action_format.py
from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig

env = AlfWorldEnvWrapper(AlfWorldConfig())
env.initialize()

# 测试不同格式的动作
test_actions = [
    "go to countertop 1",
    "Action: go to countertop 1",
    "Thought: I need to find something.\nAction: go to countertop 1"
]

obs = env.reset("0")
for action in test_actions:
    try:
        parsed = env.parse_action(action)
        print(f"Input: {action[:50]}")
        print(f"Parsed: {parsed}")
        obs, reward, done, info = env.step(parsed)
        print(f"Result: reward={reward}, done={done}\n")
    except Exception as e:
        print(f"Error: {e}\n")
```

### 2. 对比 SFT 轨迹执行

```python
# 使用 test_gold_trajectories.py 的逻辑
# 对比直接执行 SFT 动作 vs 通过 _build_tree_from_sft 执行
```

### 3. 检查环境状态

```python
# 确保 cloned_env 的状态与主环境一致
# 检查 clone() 方法是否正确实现
```

## 建议的修复优先级

1. **高优先级**：修复动作执行逻辑（方案 A）
   - 这是导致无法获得奖励的根本原因
   - 需要确保动作格式一致性

2. **中优先级**：添加调试日志
   - 帮助定位具体的格式不一致问题
   - 便于后续调试

3. **低优先级**：修复动作显示（方案 B）
   - 这只是显示问题，不影响功能
   - 可以通过查看 `raw_action` 字段解决

## 相关代码位置

- `mcts_llm/core/searcher.py:_build_tree_from_sft` (line 403-494)
- `mcts_llm/env/alfworld_env.py:parse_action` (line 266-310)
- `mcts_llm/env/alfworld_env.py:step` (line 217-264)
- `run_mcts_llm.py:collect_mcts_tree_data` (line 119-189)
- `test_gold_trajectories.py:parse_action_from_response` (line 33-42)
- `test_gold_trajectories.py:replay_trajectory` (line 69-143)
