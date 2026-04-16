# 轨迹保存功能说明

## 概述

MCTS搜索现在除了保存完整的搜索树数据外，还会自动保存所有从根节点到终止节点（或叶子节点）的完整轨迹，按标准messages格式存储。

## 输出文件

每个任务会生成两个文件：

1. **task_{idx:04d}_mcts.json** - 完整的MCTS树数据（原有格式）
2. **task_traj_{idx:04d}.json** - 所有完整轨迹的集合（新增）

## 轨迹文件格式

```json
{
  "task_idx": 0,
  "num_trajectories": 5,
  "trajectories": [
    {
      "trajectory_id": "0_0_1",
      "task_id": "pick_cool_then_place_in_recep-Apple-None-SinkBasin-11_trial_...",
      "task_idx": 0,
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "assistant", "content": "OK. I'll follow..."},
        {"role": "user", "content": "Task: ..."},
        {"role": "assistant", "content": "Thought: ...\n\nAction: ..."},
        {"role": "user", "content": "Observation: ..."},
        ...
      ],
      "is_terminal": true,
      "is_success": true,
      "total_reward": 1.0,
      "depth": 3,
      "leaf_node_stats": {
        "visit_count": 10,
        "q_value": 0.85,
        "prior": 0.5,
        "entropy": 0.3
      }
    },
    ...
  ]
}
```

## 轨迹字段说明

| 字段 | 说明 |
|------|------|
| `trajectory_id` | 轨迹唯一标识，使用叶节点的ID（如 "0_0_1"） |
| `task_id` | 任务ID |
| `task_idx` | 任务索引 |
| `messages` | 标准messages格式对话历史，可直接用于模型训练 |
| `is_terminal` | 是否到达终止节点 |
| `is_success` | 是否成功完成任务 |
| `total_reward` | 累积奖励 |
| `depth` | 轨迹深度 |
| `leaf_node_stats` | 叶节点的MCTS统计信息 |

## 使用场景

### 1. 直接用于SFT训练

```python
import json

# 加载轨迹数据
with open("task_traj_0000.json", "r") as f:
    data = json.load(f)

# 提取messages用于训练
for traj in data["trajectories"]:
    messages = traj["messages"]
    # 可以直接用于模型训练
    # model.train(messages)
```

### 2. 筛选成功轨迹

```python
# 只选择成功完成的轨迹
success_trajectories = [
    traj for traj in data["trajectories"]
    if traj["is_success"]
]
```

### 3. 按Q值筛选高质量轨迹

```python
# 选择Q值最高的轨迹
best_trajectories = sorted(
    data["trajectories"],
    key=lambda x: x["leaf_node_stats"]["q_value"],
    reverse=True
)[:10]
```

## 与树数据文件的区别

| 特性 | task_{idx}_mcts.json | task_traj_{idx}.json |
|------|---------------------|----------------------|
| 内容 | 完整的MCTS树结构 | 所有从根到叶的轨迹 |
| 节点 | 包含所有中间节点 | 只包含终止/叶子节点 |
| messages | 每个节点都有 | 只有完整轨迹 |
| 用途 | 分析搜索过程、可视化 | 直接用于训练 |
| 大小 | 较大 | 较小（去冗余） |

## 实现细节

轨迹收集逻辑位于 `run_mcts_llm.py`：

```python
def collect_all_trajectories(root: MCTSNode, task_id: str, task_idx: int) -> List[Dict[str, Any]]:
    """收集从根节点到所有终止节点（或叶子节点）的完整轨迹"""
    trajectories = []

    def traverse(node: MCTSNode, node_id: str = "0"):
        # 如果是终止节点或叶子节点，记录完整轨迹
        if node.is_terminal or (node.is_leaf and node != root):
            trajectory = {
                "trajectory_id": node_id,
                "task_id": task_id,
                "task_idx": task_idx,
                "messages": node.messages,
                ...
            }
            trajectories.append(trajectory)
            return

        # 递归遍历子节点
        for i, (action, child) in enumerate(node.children.items()):
            child_id = f"{node_id}_{i}"
            traverse(child, child_id)

    traverse(root)
    return trajectories
```

## 注意事项

1. 轨迹ID格式为 `{parent_id}_{child_index}`，根节点为 "0"
2. 只有终止节点或真正的叶子节点才会被记录为一条完整轨迹
3. 中间节点的messages不会被单独记录（避免冗余）
4. messages格式与AgentGym数据集格式一致，可直接混用
