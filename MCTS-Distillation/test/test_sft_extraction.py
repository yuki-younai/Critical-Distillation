#!/usr/bin/env python3
"""
测试 SFT 轨迹提取逻辑
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import json

# 加载数据集
dataset_file = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v3/alfworld_train.json"
print(f"[*] Loading dataset from {dataset_file}")

with open(dataset_file, 'r') as f:
    data = json.load(f)

print(f"[+] Loaded {len(data)} items")

# 测试第一个item
item = data[0]
print(f"\n[*] Testing item: {item.get('item_id', 'unknown')}")

# 手动解析
conversations = item.get("conversations", [])
print(f"\n[*] Conversations structure:")
for i, conv in enumerate(conversations[:8]):  # 只显示前8条
    from_who = conv.get("from")
    loss = conv.get("loss")
    value = conv.get("value", "")[:80]
    print(f"  [{i}] from={from_who:6s}, loss={str(loss):5s}, value={value!r}...")

# 使用修复后的函数
from run_mcts_llm import extract_sft_trajectory

initial_messages, trajectory = extract_sft_trajectory(item)

print(f"\n[*] Extracted initial_messages ({len(initial_messages)} messages):")
for i, msg in enumerate(initial_messages):
    print(f"  [{i}] role={msg['role']}, content={msg['content'][:80]!r}...")

print(f"\n[*] Extracted trajectory ({len(trajectory)} steps):")
for i, (obs, action) in enumerate(trajectory[:3]):  # 只显示前3步
    print(f"\n  Step {i}:")
    print(f"    Observation: {obs[:80]!r}...")
    print(f"    Action: {action[:80]!r}...")

# 验证动作格式
print("\n[*] Verifying action format:")
for i, (obs, action) in enumerate(trajectory[:3]):
    has_thought = "Thought:" in action
    has_action = "Action:" in action
    print(f"  Step {i}: has_thought={has_thought}, has_action={has_action}")

print("\n[+] Test completed")
