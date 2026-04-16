#!/usr/bin/env python3
"""
MCTS 扩展问题诊断脚本

用于分析为什么 MCTS 只扩展了一个节点或没有扩展
"""

import json
import sys
from pathlib import Path


def analyze_mcts_result(filepath: str):
    """分析 MCTS 结果文件"""
    with open(filepath, 'r') as f:
        data = json.load(f)

    print(f"\n{'='*60}")
    print(f"分析文件: {filepath}")
    print(f"{'='*60}")

    # 基本信息
    print(f"\n[基本信息]")
    print(f"  任务ID: {data.get('task_id', 'N/A')}")
    print(f"  树大小: {data.get('tree_size', 0)} 节点")
    print(f"  树深度: {data.get('tree_depth', 0)}")
    print(f"  根节点访问: {data.get('root_visits', 0)}")
    print(f"  搜索时间: {data.get('search_time', 0):.2f}s")

    # 黄金路径
    golden_ids = data.get('golden_path_ids', [])
    print(f"\n[黄金路径]")
    print(f"  黄金路径节点数: {len(golden_ids)}")
    print(f"  黄金路径ID: {golden_ids}")

    # 节点分析
    nodes = data.get('nodes', [])
    golden_nodes = [n for n in nodes if n.get('is_golden_path')]
    non_golden = [n for n in nodes if not n.get('is_golden_path')]

    print(f"\n[节点分布]")
    print(f"  总节点: {len(nodes)}")
    print(f"  黄金路径节点: {len(golden_nodes)}")
    print(f"  非黄金路径节点: {len(non_golden)}")

    # 检查扩展问题
    print(f"\n[扩展分析]")

    # 按父节点分组
    children_by_parent = {}
    for node in nodes:
        node_id = node.get('node_id', '')
        parent_id = '_'.join(node_id.split('_')[:-1]) if '_' in node_id else 'root'
        if parent_id not in children_by_parent:
            children_by_parent[parent_id] = []
        children_by_parent[parent_id].append(node)

    # 检查每个节点的子节点数
    print(f"\n  节点子节点数分布:")
    for node_id, children in sorted(children_by_parent.items()):
        if node_id == 'root':
            continue
        parent = next((n for n in nodes if n.get('node_id') == node_id), None)
        if parent:
            is_golden = parent.get('is_golden_path', False)
            visit = parent.get('visit_count', 0)
            print(f"    {node_id}: {len(children)} children, visits={visit}, golden={is_golden}")

    # 检查非黄金路径节点的访问情况
    print(f"\n  非黄金路径节点访问统计:")
    if non_golden:
        for node in non_golden[:10]:  # 只显示前10个
            node_id = node.get('node_id', 'N/A')
            visit = node.get('visit_count', 0)
            q = node.get('q_value', 0)
            action = node.get('action', 'N/A')[:30]
            print(f"    {node_id}: visits={visit}, Q={q:.3f}, action='{action}'")
    else:
        print(f"    没有非黄金路径节点！")

    # 问题诊断
    print(f"\n[问题诊断]")
    if len(non_golden) == 0:
        print("  ❌ 严重: 没有非黄金路径节点，MCTS 完全没有扩展！")
        print("     可能原因:")
        print("     1. LLM 生成的动作与黄金路径动作完全相同")
        print("     2. 动作解析失败")
        print("     3. 扩展逻辑有 bug")
    elif len(non_golden) < 5:
        print(f"  ⚠️  警告: 只有 {len(non_golden)} 个非黄金路径节点，扩展不足")
        print("     可能原因:")
        print("     1. 探索系数太小")
        print("     2. 模拟次数太少")
        print("     3. LLM 生成的动作重复")
    else:
        print(f"  ✅ 扩展正常: {len(non_golden)} 个非黄金路径节点")

    # 检查黄金路径访问
    print(f"\n[黄金路径访问统计]")
    for node in golden_nodes:
        node_id = node.get('node_id', 'N/A')
        visit = node.get('visit_count', 0)
        q = node.get('q_value', 0)
        action = (node.get('action', 'N/A') or 'N/A')[:40]
        print(f"  {node_id}: visits={visit}, Q={q:.3f}, action='{action}'")

    print(f"\n{'='*60}\n")


def main():
    if len(sys.argv) < 2:
        # 自动查找最新的结果文件
        results_dir = Path("./mcts_results")
        if not results_dir.exists():
            print("错误: 找不到 mcts_results 目录")
            sys.exit(1)

        # 查找所有 task_*_mcts.json 文件
        json_files = list(results_dir.rglob("task_*_mcts.json"))
        if not json_files:
            print("错误: 找不到任何 task_*_mcts.json 文件")
            sys.exit(1)

        # 按修改时间排序，取最新的
        json_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        filepath = str(json_files[0])
        print(f"自动选择最新文件: {filepath}")
    else:
        filepath = sys.argv[1]

    analyze_mcts_result(filepath)


if __name__ == "__main__":
    main()
