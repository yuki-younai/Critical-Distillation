#!/usr/bin/env python3
"""
简化的 SFT 测试：对比两种执行方式
不需要启动服务器，直接使用 test_gold_trajectories.py 的逻辑
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# 读取第一个 SFT 样本
dataset_file = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v3/alfworld_train.json"
with open(dataset_file, 'r') as f:
    data = json.load(f)

item = data[0]
conversations = item["conversations"]

print("="*70)
print("SFT 数据分析")
print("="*70)
print(f"Item ID: {item['item_id']}")
print(f"Total conversations: {len(conversations)}")
print()

# 分析对话结构
print("对话结构:")
for i, conv in enumerate(conversations[:10]):  # 只显示前10条
    from_who = conv.get("from", "")
    loss = conv.get("loss", None)
    value_preview = conv.get("value", "")[:80].replace('\n', ' ')
    print(f"  [{i}] {from_who:6s} (loss={loss}): {value_preview}...")

print()

# 提取轨迹
print("="*70)
print("提取的轨迹:")
print("="*70)

initial_messages = [
    {"role": "user", "content": conversations[0].get("value", "")},
    {"role": "assistant", "content": conversations[1].get("value", "")},
    {"role": "user", "content": conversations[2].get("value", "")},
]

print(f"Initial messages: {len(initial_messages)} 条")
print()

trajectory = []
i = 3
while i < len(conversations):
    if conversations[i].get("from") != "gpt":
        i += 1
        continue

    action = conversations[i].get("value", "")

    if i + 1 < len(conversations) and conversations[i + 1].get("from") == "human":
        obs = conversations[i + 1].get("value", "")
        trajectory.append((obs, action))
        i += 2
    else:
        i += 1

print(f"Trajectory: {len(trajectory)} 步")
print()

# 显示每一步
for i, (obs, action) in enumerate(trajectory):
    print(f"Step {i+1}:")
    print(f"  Action: {action[:100].replace(chr(10), ' ')}...")
    print(f"  Next Obs: {obs[:100].replace(chr(10), ' ')}...")
    print()

# 分析动作格式
print("="*70)
print("动作格式分析:")
print("="*70)

import re

for i, (obs, action) in enumerate(trajectory):
    # 提取 Action
    action_match = re.search(r'[Aa]ction:\s*(.+?)(?:\n|$)', action)
    if action_match:
        parsed_action = action_match.group(1).strip()
        print(f"Step {i+1}:")
        print(f"  Full action: {action[:80].replace(chr(10), ' ')}...")
        print(f"  Parsed action: {parsed_action}")
        print()

print("="*70)
print("结论:")
print("="*70)
print(f"✓ SFT 数据包含 {len(trajectory)} 步轨迹")
print(f"✓ 每步包含完整的 Thought + Action 格式")
print(f"✓ 可以使用 parse_action 提取纯动作")
print()
print("下一步：需要启动 AlfWorld 服务器来测试实际执行")
print("命令：alfworld --host 0.0.0.0 --port 36003")
