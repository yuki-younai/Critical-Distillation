# SFT 轨迹提取问题修复

## 发现的关键问题

### 问题：SFT 轨迹提取不完整

**根本原因**：`extract_sft_trajectory` 函数只提取有对应环境反馈（observation）的动作，但 **最后一个动作**（执行后会得到奖励的动作）在 SFT 数据中没有对应的 observation，因此被跳过了。

### 数据格式分析

以第一个样本为例：

```
conversations[0]: human - 系统提示词
conversations[1]: gpt - "OK. I'll follow..."
conversations[2]: human - 初始观察
conversations[3]: gpt - 第一个动作 (Thought: ... Action: go to desk 1)
conversations[4]: human - 环境反馈
conversations[5]: gpt - 第二个动作 (Action: take alarmclock 1 from desk 1)
conversations[6]: human - 环境反馈
conversations[7]: gpt - 第三个动作 (Thought: ... Action: go to dresser 1)
conversations[8]: human - 环境反馈
conversations[9]: gpt - 第四个动作 (Action: use desklamp 1)  ← 最后一个动作，没有对应的 observation
```

**原始提取逻辑**：
```python
if i + 1 < len(conversations) and conversations[i + 1].get("from") == "human":
    obs = conversations[i + 1].get("value", "")
    trajectory.append((obs, action))
    i += 2
else:
    i += 1  # 跳过没有 observation 的动作
```

**结果**：只提取了 3 个动作，漏掉了最后一个关键动作（use desklamp 1），导致任务无法完成。

## 修复方案

### 修改 1：`run_mcts_llm.py:extract_sft_trajectory`

```python
if i + 1 < len(conversations) and conversations[i + 1].get("from") == "human":
    obs = conversations[i + 1].get("value", "")
    trajectory.append((obs, action))
    i += 2
else:
    # 最后一个动作：没有对应的 observation
    # 使用空字符串作为占位符，实际执行时会获取真实的 observation
    trajectory.append(("", action))
    i += 1
```

### 修改 2：`test_sft_fix.py:extract_sft_trajectory`

同样的修改。

### 修改 3：`searcher.py:_build_tree_from_sft`

已经有处理逻辑，使用 `actual_next_obs` 替代 SFT 数据中的 `next_obs`：

```python
# 执行解析后的动作获取真实状态
actual_next_obs, reward, done, info = cloned_env.step(parsed_action)

# 使用实际执行的观察（而不是 SFT 数据中的观察）
child_messages.append({"role": "user", "content": actual_next_obs})
```

这样即使 SFT 数据中的 `next_obs` 是空字符串，也能获取真实的环境反馈。

## 验证

### 1. 数据分析

运行 `analyze_sft_data.py` 查看提取的轨迹：

```bash
python analyze_sft_data.py
```

**修复前**：
```
Trajectory: 3 步
Step 1: go to desk 1
Step 2: take alarmclock 1 from desk 1
Step 3: go to dresser 1
```

**修复后**：
```
Trajectory: 4 步
Step 1: go to desk 1
Step 2: take alarmclock 1 from desk 1
Step 3: go to dresser 1
Step 4: use desklamp 1  ← 新增
```

### 2. 完整测试

需要启动 AlfWorld 服务器：

```bash
# 启动服务器
alfworld --host 0.0.0.0 --port 36003

# 运行测试
python test_sft_fix.py --n_samples 3 --verbose
```

**预期结果**：
- 轨迹包含 4 步
- 最后一步执行后 `done=True`, `reward=1.0`
- 显示 `✓ SUCCESS: Final reward = 1.00`

### 3. 运行 MCTS 搜索

```bash
./run_qwen_alfworld_sft.sh
```

**预期日志**：
```
[*] Building tree from SFT trajectory (4 steps)
  Step 1: action='go to desk 1', reward=0.00, done=False, ...
  Step 2: action='take alarmclock 1 from desk 1', reward=0.00, done=False, ...
  Step 3: action='go to dresser 1', reward=0.00, done=False, ...
  Step 4: action='use desklamp 1', reward=1.00, done=True, ...
  [+] SFT trajectory completed successfully at step 4, final_reward=1.00
```

## 其他修复

### 1. 除零错误修复（searcher.py）

```python
# 修复前
self.stats.avg_iteration_time = self.stats.total_time / self.config.n_simulations

# 修复后
self.stats.avg_iteration_time = self.stats.total_time / self.config.n_simulations if self.config.n_simulations > 0 else 0
```

### 2. 增强调试日志（searcher.py）

- 添加观察对比逻辑
- 显示 reward 和 done 状态
- 显示最终奖励

### 3. 改进数据收集（run_mcts_llm.py）

- 添加 `full_action` 字段
- 添加 `parsed_action` 字段

## 总结

**核心问题**：SFT 数据中最后一个动作没有对应的环境反馈，导致提取逻辑跳过了它。

**解决方案**：修改提取逻辑，对于没有对应 observation 的动作，使用空字符串作为占位符，实际执行时会获取真实的环境反馈。

**影响**：
- 修复前：轨迹不完整，无法获得最终奖励
- 修复后：轨迹完整，可以正确获得最终奖励

## 相关文件

- `run_mcts_llm.py` - 主入口脚本（已修改）
- `test_sft_fix.py` - 测试脚本（已修改）
- `mcts_llm/core/searcher.py` - MCTS 搜索器（已修改）
- `analyze_sft_data.py` - 数据分析脚本（新增）
