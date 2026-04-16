#!/usr/bin/env python3
"""
诊断 MCTS 扩展问题
分析为什么只扩展一次
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

def analyze_mcts_tree(json_file):
    """分析 MCTS 树的扩展情况"""

    with open(json_file, 'r') as f:
        data = json.load(f)

    print("="*70)
    print("MCTS Tree Analysis")
    print("="*70)
    print(f"Task: {data['task_id'][:60]}...")
    print(f"Tree size: {data['tree_size']}")
    print(f"Tree depth: {data['tree_depth']}")
    print(f"Root visits: {data['root_visits']}")
    print(f"Golden path nodes: {len(data['golden_path_ids'])}")
    print()

    # 统计节点
    nodes = data['nodes']
    golden_nodes = [n for n in nodes if n['is_golden_path']]
    non_golden_nodes = [n for n in nodes if not n['is_golden_path']]

    print(f"Golden path nodes: {len(golden_nodes)}")
    print(f"Non-golden nodes: {len(non_golden_nodes)}")
    print()

    # 按深度统计
    depth_stats = defaultdict(lambda: {'golden': 0, 'non_golden': 0})
    for node in nodes:
        depth = node['depth']
        if node['is_golden_path']:
            depth_stats[depth]['golden'] += 1
        else:
            depth_stats[depth]['non_golden'] += 1

    print("Nodes by depth:")
    for depth in sorted(depth_stats.keys()):
        stats = depth_stats[depth]
        print(f"  Depth {depth}: golden={stats['golden']}, non_golden={stats['non_golden']}, "
              f"total={stats['golden'] + stats['non_golden']}")
    print()

    # 分析访问次数
    print("Visit count distribution:")
    visit_counts = [n['visit_count'] for n in nodes]
    print(f"  Min: {min(visit_counts)}")
    print(f"  Max: {max(visit_counts)}")
    print(f"  Avg: {sum(visit_counts) / len(visit_counts):.2f}")
    print()

    # 找出访问次数最多的节点
    nodes_by_visits = sorted(nodes, key=lambda n: n['visit_count'], reverse=True)
    print("Top 10 most visited nodes:")
    for i, node in enumerate(nodes_by_visits[:10]):
        print(f"  {i+1}. Node {node['node_id']}: "
              f"visits={node['visit_count']}, "
              f"q={node['q_value']:.3f}, "
              f"golden={node['is_golden_path']}, "
              f"children={len(node['children'])}")
    print()

    # 分析子节点数
    print("Children count distribution:")
    children_counts = [len(n['children']) for n in nodes]
    print(f"  Min: {min(children_counts)}")
    print(f"  Max: {max(children_counts)}")
    print(f"  Avg: {sum(children_counts) / len(children_counts):.2f}")
    print()

    # 找出有多个子节点的节点
    nodes_with_children = [n for n in nodes if len(n['children']) > 0]
    print(f"Nodes with children: {len(nodes_with_children)}")
    for node in nodes_with_children:
        print(f"  Node {node['node_id']}: "
              f"children={len(node['children'])}, "
              f"visits={node['visit_count']}, "
              f"golden={node['is_golden_path']}")
    print()

    # 分析 Q 值
    print("Q value distribution:")
    q_values = [n['q_value'] for n in nodes if n['visit_count'] > 0]
    if q_values:
        print(f"  Min: {min(q_values):.3f}")
        print(f"  Max: {max(q_values):.3f}")
        print(f"  Avg: {sum(q_values) / len(q_values):.3f}")
    print()

    # 分析非黄金路径节点的 Q 值
    non_golden_q = [n['q_value'] for n in non_golden_nodes if n['visit_count'] > 0]
    if non_golden_q:
        print("Non-golden nodes Q values:")
        print(f"  Min: {min(non_golden_q):.3f}")
        print(f"  Max: {max(non_golden_q):.3f}")
        print(f"  Avg: {sum(non_golden_q) / len(non_golden_q):.3f}")
    else:
        print("Non-golden nodes: No visited nodes")
    print()

    # 检查是否只扩展了一次
    if len(non_golden_nodes) <= 3:
        print("⚠️  WARNING: Very few non-golden nodes!")
        print("   This suggests MCTS is not exploring much.")
        print()
        print("Possible reasons:")
        print("  1. c_puct too small (not enough exploration)")
        print("  2. Selection always chooses golden path")
        print("  3. New branches have low Q values (failed)")
        print()
        print("Suggestions:")
        print("  - Increase c_puct (e.g., from 1.414 to 3.0 or 5.0)")
        print("  - Use epsilon-greedy strategy")
        print("  - Check if new branches are failing (low reward)")

    print("="*70)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose_expansion.py <mcts_result.json>")
        print()
        print("Example:")
        print("  python diagnose_expansion.py mcts_results/task_0000_mcts.json")
        sys.exit(1)

    json_file = sys.argv[1]
    if not Path(json_file).exists():
        print(f"Error: File not found: {json_file}")
        sys.exit(1)

    analyze_mcts_tree(json_file)
