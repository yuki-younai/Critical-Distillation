# MCTS采样轨迹验证工具

## 概述

`verify_sampled_trajectories.py` 用于验证MCTS采样轨迹的正确性。它会：

1. 从 `task_traj_{idx}.json` 文件中加载轨迹
2. 为每个轨迹新建环境（确保环境状态干净）
3. 逐轮验证动作和环境观察是否与保存的数据一致
4. 检测环境克隆等操作是否影响了环境的正确执行

## 使用方法

### 基本使用

```bash
cd /data/szs/250010072/gwy/Agent-Distillation/ExpDistillation

python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/Qwen2.5-3B-Instruct_RandomPUCT_T1.0_20260308_163445/task_traj_0000.json \
    --env_server http://127.0.0.1:36003
```

### 详细输出

```bash
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/.../task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --verbose \
    --max_trajectories 5
```

### 严格匹配模式

默认使用模糊匹配（忽略空白字符差异），如果需要严格匹配：

```bash
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/.../task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --strict
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--traj_file` | 轨迹文件路径（必需） | - |
| `--env_server` | AlfWorld服务器地址 | http://127.0.0.1:36003 |
| `--mapping_file` | 映射文件路径（可选） | None |
| `--max_trajectories` | 最大验证轨迹数 | None（全部） |
| `--output` | 验证结果输出文件 | ./trajectory_verification_results.json |
| `--verbose` | 详细输出 | False |
| `--strict` | 严格匹配模式 | False |

## 输出结果

### 控制台输出示例

```
======================================================================
Verification Summary
======================================================================
Total trajectories: 76
All steps match: 74 (97.4%)
Has errors: 0
Step match rate: 98.9% (342/346)

Mismatched Trajectories (first 10):
  - 0_0_1_2_0: 5 steps
      Step 3: content differs
======================================================================
```

### 结果文件格式

```json
{
  "total_trajectories": 76,
  "all_match_count": 74,
  "has_error_count": 0,
  "results": [
    {
      "trajectory_id": "0_0_0_0_0",
      "task_id": "look_at_obj_in_light-AlarmClock-None-DeskLamp-301_trial_...",
      "task_idx": 0,
      "num_steps": 4,
      "all_steps_match": true,
      "is_terminal_match": true,
      "is_success_match": true,
      "error_msg": null,
      "step_results": [
        {
          "step": 0,
          "action": "go to desk 1",
          "obs_match": true,
          "reward": 0.0,
          "done": false,
          "error_msg": null
        },
        ...
      ]
    }
  ]
}
```

## 验证逻辑

### 1. 动作提取

从messages中提取assistant的action：
- 解析 `Action: xxx` 格式的内容
- 与保存的轨迹中的动作一致

### 2. 观察比较

**模糊匹配（默认）**：
- 标准化观察文本（去除多余空白）
- 比较核心内容是否一致
- 忽略格式差异

**严格匹配（`--strict`）**：
- 完全字符级比较
- 任何差异都视为不匹配

### 3. 环境重建

对于每个轨迹：
1. 新建环境实例
2. 通过 `env.reset()` 重置到任务初始状态
3. 逐步执行动作
4. 对比每一步的观察

这样可以确保：
- 环境状态是干净的
- 没有受到之前轨迹的影响
- 环境克隆等操作没有引入错误

## 常见问题

### 观察不匹配的可能原因

1. **环境随机性**：某些环境可能有随机因素
2. **动作解析差异**：保存时和验证时的动作解析不一致
3. **环境问题**：环境服务器状态不一致
4. **克隆问题**：如果使用了环境克隆，可能引入了状态差异

### 排查步骤

1. 首先检查 `--verbose` 输出，查看具体哪一步不匹配
2. 对比期望观察和实际观察的差异
3. 检查动作是否正确解析和执行
4. 尝试使用 `--strict` 模式确认是否为格式问题

## 与 test_gold_trajectories.py 的区别

| 特性 | test_gold_trajectories.py | verify_sampled_trajectories.py |
|------|---------------------------|--------------------------------|
| 输入数据 | alfworld_train.json (SFT数据) | task_traj_{idx}.json (MCTS采样) |
| 验证目标 | 黄金轨迹是否能成功 | 采样轨迹的环境一致性 |
| 观察对比 | 不对比观察 | 逐轮对比观察 |
| 环境重建 | 每个任务重置 | 每个轨迹新建环境 |
| 重点 | 任务完成度 | 环境执行正确性 |
