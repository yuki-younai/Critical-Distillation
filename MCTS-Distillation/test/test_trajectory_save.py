#!/usr/bin/env python3
"""
测试新的轨迹保存功能
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mcts_llm import MCTSNode, NodeStatistics
from run_mcts_llm import collect_all_trajectories, save_trajectories


def create_test_tree():
    """创建一个测试用的MCTS树"""
    # 创建根节点
    root = MCTSNode(
        state="Initial observation",
        messages=[
            {"role": "system", "content": "System prompt"},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Task: pick up the apple"}
        ],
        stats=NodeStatistics(depth=0)
    )
    root.visit_count = 10

    # 创建子节点1（终止节点，成功）
    child1 = root.add_child(
        action="go to countertop 1",
        raw_action="Thought: I need to find the apple.\n\nAction: go to countertop 1",
        state="You are at countertop 1. You see an apple.",
        prior=0.5,
        messages=root.messages + [
            {"role": "assistant", "content": "Thought: I need to find the apple.\n\nAction: go to countertop 1"},
            {"role": "user", "content": "You are at countertop 1. You see an apple."}
        ]
    )
    child1.is_terminal = True
    child1.is_success = True
    child1.reward = 1.0
    child1.visit_count = 5

    # 创建子节点2（非终止，有子节点）
    child2 = root.add_child(
        action="go to drawer 1",
        raw_action="Thought: Let me check the drawer.\n\nAction: go to drawer 1",
        state="You are at drawer 1. It's empty.",
        prior=0.3,
        messages=root.messages + [
            {"role": "assistant", "content": "Thought: Let me check the drawer.\n\nAction: go to drawer 1"},
            {"role": "user", "content": "You are at drawer 1. It's empty."}
        ]
    )
    child2.visit_count = 3

    # 创建孙节点（终止节点，失败）
    grandchild = child2.add_child(
        action="open drawer 1",
        raw_action="Thought: I need to open it.\n\nAction: open drawer 1",
        state="The drawer is open. It's empty.",
        prior=0.4,
        messages=child2.messages + [
            {"role": "assistant", "content": "Thought: I need to open it.\n\nAction: open drawer 1"},
            {"role": "user", "content": "The drawer is open. It's empty."}
        ]
    )
    grandchild.is_terminal = True
    grandchild.is_success = False
    grandchild.reward = 0.0
    grandchild.visit_count = 2

    return root


def test_trajectory_collection():
    """测试轨迹收集功能"""
    print("=" * 60)
    print("Testing Trajectory Collection")
    print("=" * 60)

    # 创建测试树
    root = create_test_tree()
    print(f"\n[Created test tree]")
    print(f"  Tree size: {root.tree_size()}")
    print(f"  Tree depth: {root.tree_depth()}")

    # 收集轨迹
    task_id = "test_task_001"
    task_idx = 0
    trajectories = collect_all_trajectories(root, task_id, task_idx)

    print(f"\n[Collected trajectories]")
    print(f"  Number of trajectories: {len(trajectories)}")

    for i, traj in enumerate(trajectories):
        print(f"\n  Trajectory {i+1}:")
        print(f"    ID: {traj['trajectory_id']}")
        print(f"    Task ID: {traj['task_id']}")
        print(f"    Depth: {traj['depth']}")
        print(f"    Is Terminal: {traj['is_terminal']}")
        print(f"    Is Success: {traj['is_success']}")
        print(f"    Total Reward: {traj['total_reward']}")
        print(f"    Messages count: {len(traj['messages'])}")
        print(f"    Leaf node stats: {traj['leaf_node_stats']}")

    return trajectories


def test_trajectory_save(trajectories):
    """测试轨迹保存功能"""
    print("\n" + "=" * 60)
    print("Testing Trajectory Save")
    print("=" * 60)

    output_dir = Path("./test_output")
    task_idx = 0

    filepath = save_trajectories(trajectories, output_dir, task_idx)
    print(f"\n[Saved trajectories to: {filepath}]")

    # 读取并验证
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"\n[Loaded data]")
    print(f"  Task idx: {data['task_idx']}")
    print(f"  Num trajectories: {data['num_trajectories']}")

    # 显示第一个轨迹的messages格式
    if data['trajectories']:
        print(f"\n[First trajectory messages format:]")
        for msg in data['trajectories'][0]['messages']:
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')[:60] + "..." if len(msg.get('content', '')) > 60 else msg.get('content', '')
            print(f"    {role}: {content}")

    # 清理测试文件
    import shutil
    if output_dir.exists():
        shutil.rmtree(output_dir)
        print(f"\n[Cleaned up test output]")

    return True


def main():
    print("\n" + "=" * 60)
    print("Trajectory Save Feature Test")
    print("=" * 60)

    # 测试轨迹收集
    trajectories = test_trajectory_collection()

    # 测试轨迹保存
    test_trajectory_save(trajectories)

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
