#!/usr/bin/env python3
"""
LLM-based MCTS 数据收集
执行一次完整的MCTS搜索，收集搜索树数据用于蒸馏
用法: python run_mcts_llm.py --task_start 0 --task_end 10 [选项]
"""

import argparse
import json
import sys
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Any, Optional
import time
import copy

sys.path.insert(0, str(Path(__file__).parent))
from mcts_llm import (
    VLLMModel, APILLMModel,
    LLMMCTSSearcher, SearchConfig,
    AlfWorldEnvWrapper, AlfWorldConfig,
    MCTSNode,
    UCTSelection, PUCTSelection, RandomPUCTSelection, GreedySelection, EpsilonGreedySelection,
)


def load_dataset(dataset_file: str, start_idx: int, end_idx: int) -> list:
    """加载数据集"""
    if not os.path.exists(dataset_file):
        return []
    with open(dataset_file, 'r') as f:
        data = json.load(f)
    return data[start_idx:end_idx]


def extract_sft_trajectory(item: dict) -> Tuple[List[Dict[str, str]], List[Tuple[str, str]]]:
    """
    从AgentGym数据格式中提取SFT轨迹和初始messages

    AgentGym数据格式:
    - conversations[0]: human - 系统提示词 (loss=null)
    - conversations[1]: gpt - "OK. I'll follow..." (loss=false)
    - conversations[2]: human - 初始观察 (loss=null)
    - conversations[3]: gpt - 第一个动作 (loss=true)
    - conversations[4]: human - 环境反馈 (loss=null)
    - conversations[5]: gpt - 第二个动作 (loss=true)
    - ...

    Args:
        item: 数据集中的单个样本，包含conversations字段

    Returns:
        (initial_messages, trajectory):
        - initial_messages: 初始对话历史 [system, OK, initial_obs]
        - trajectory: [(observation, full_action), ...] 轨迹列表
          其中 observation 是环境反馈，full_action 是完整的 gpt 回复（包含 Thought 和 Action）
    """
    conversations = item.get("conversations", [])
    if len(conversations) < 4:
        return [], []

    # 构建 initial_messages（前3条：系统提示词 + OK + 初始观察）
    initial_messages = [
        {"role": "user", "content": conversations[0].get("value", "")},
        {"role": "assistant", "content": conversations[1].get("value", "")},
        {"role": "user", "content": conversations[2].get("value", "")},
    ]

    # 提取轨迹（从第3条开始，每隔2条是一个 observation-action pair）
    trajectory = []
    i = 3  # 从第3条开始（第一个动作）
    while i < len(conversations):
        # 当前应该是 gpt 的动作
        if conversations[i].get("from") != "gpt":
            i += 1
            continue

        action = conversations[i].get("value", "")

        # 查找下一个 human 的 observation
        if i + 1 < len(conversations) and conversations[i + 1].get("from") == "human":
            obs = conversations[i + 1].get("value", "")
            trajectory.append((obs, action))
            i += 2
        else:
            # 最后一个动作：没有对应的 observation
            # 使用空字符串作为占位符，实际执行时会获取真实的 observation
            trajectory.append(("", action))
            i += 1

    return initial_messages, trajectory


def get_game_idx(item_id: str, mappings: list) -> int:
    """从item_id获取游戏索引"""
    if "_trial_" not in item_id:
        return -1
    parts = item_id.split("_trial_")
    task_type = parts[0]
    task_id = "trial_" + parts[1]
    for idx, item in enumerate(mappings):
        if item.get("task_type") == task_type and item.get("task_id") == task_id:
            return idx
    return -1


def extract_available_actions(obs: str) -> List[str]:
    """从观察中提取可用动作列表"""
    if not obs:
        return []
    # 匹配 "AVAILABLE ACTIONS: action1,action2,..." 格式
    import re
    match = re.search(r'AVAILABLE ACTIONS:\s*([^\n]+)', obs)
    if match:
        actions_str = match.group(1)
        # 按逗号分割，去除空格
        return [a.strip() for a in actions_str.split(',') if a.strip()]
    return []


def calculate_critical_decision_score(node: MCTSNode, alpha: float = 0.90) -> float:
    """
    关键决策点评分（极简版，增强alpha影响）
    - 成功率接近0.5时最不确定
    - alpha: 深度衰减系数（唯一可调参数，范围0.5-1.0）

    Returns:
        0-1分数，越接近1表示该节点越关键
    """
    # 1. 必须有统计量
    if node.visit_count < 3:
        return 0.0

    # 2. 必须有分支
    if len(node.children) < 2:
        return 0.0

    # 3. 成功率接近0.5时最不确定
    uncertainty = 1 - abs(2 * node.q_value - 1)

    # 4. 深度因子（depth*2增强深度影响）
    depth = node.stats.depth if node.stats else 0
    depth_factor = alpha ** (depth * 2)

    return uncertainty * depth_factor


def calculate_backtrack_score(node: MCTSNode, beta: float = 0.5) -> float:
    """
    回溯评分：识别"选错路"的节点（应该回溯重新选择）

    定义：当前节点失败/低价值，但兄弟节点成功/高价值

    Args:
        beta: 失败程度权重（0-1，默认0.5平衡）
              0.3 = 更强调兄弟成功（只要兄弟成功就回溯）
              0.5 = 平衡（推荐）
              0.7 = 更强调自身失败（自己很失败才回溯）

    Returns:
        0-1分数，越高表示越应该回溯
    """
    # 1. 必须有父节点和兄弟节点（否则无法回溯）
    if not node.parent or len(node.parent.children) < 2:
        return 0.0

    # 2. 必须有访问统计
    if node.visit_count < 2:
        return 0.0

    # 3. 计算自身失败程度（Q值越低，失败程度越高）
    # 注意：关键决策节点(Q≈0.5)不应该被视为回溯节点
    # 只有明确失败的节点(Q < 0.3)才可能成为回溯节点
    if node.q_value >= 0.35:
        return 0.0  # Q值不够低，不是失败路径

    self_failure = 1 - min(1.0, max(0.0, node.q_value))

    # 4. 计算兄弟成功程度（兄弟中最好的结果）
    siblings = [c for c in node.parent.children.values() if c != node]
    if not siblings:
        return 0.0

    # 考虑兄弟的成功率、访问次数、是否有成功终止
    best_sibling_score = 0.0
    for s in siblings:
        # 兄弟的Q值 + 成功终止奖励
        s_score = s.q_value
        if s.is_success:
            s_score = 1.0  # 成功终止给满分
        elif s.is_terminal and not s.is_success:
            s_score = 0.0  # 失败终止给0分
        best_sibling_score = max(best_sibling_score, s_score)

    # 5. 综合评分：自身失败 + 兄弟成功（差距越大越应该回溯）
    # 使用加权几何平均
    if self_failure < 0.1 or best_sibling_score < 0.1:
        return 0.0  # 过滤掉不明显的差距

    score = (self_failure ** beta) * (best_sibling_score ** (1 - beta))

    return score


def calculate_mcts_quality_score(
    root: MCTSNode,
    golden_path_nodes: List[MCTSNode],
    n_iterations: int,
    alpha: float = 0.9,
    beta: float = 0.5
) -> Dict[str, float]:
    """
    MCTS搜索质量综合评估指标

    设计目标：
    1. 避免大面积无成功节点但大量探索的情况
    2. 决策节点和回溯节点得分高
    3. 黄金轨迹上分支分布更均匀（不只是浅层）

    Args:
        root: 根节点
        golden_path_nodes: 黄金轨迹节点列表
        n_iterations: 总迭代次数
        alpha: 关键决策点评分参数
        beta: 回溯评分参数

    Returns:
        包含各项子指标和综合得分的字典
    """
    from collections import defaultdict
    import math

    # ===== 1. 信息价值指标 (Information Value) =====
    # 统计关键决策点和回溯节点的得分
    critical_scores = []
    backtrack_scores = []

    def traverse_for_info_value(node: MCTSNode):
        if node.visit_count >= 3:
            c_score = calculate_critical_decision_score(node, alpha)
            if c_score > 0.01:
                critical_scores.append(c_score)

            b_score = calculate_backtrack_score(node, beta)
            if b_score > 0.01:
                backtrack_scores.append(b_score)

        for child in node.children.values():
            traverse_for_info_value(child)

    traverse_for_info_value(root)

    # 信息价值 = 高价值节点数 / 总迭代次数 * 平均得分
    n_high_value_nodes = len(critical_scores) + len(backtrack_scores)
    avg_critical_score = sum(critical_scores) / len(critical_scores) if critical_scores else 0
    avg_backtrack_score = sum(backtrack_scores) / len(backtrack_scores) if backtrack_scores else 0

    info_value = (n_high_value_nodes / max(1, n_iterations)) * \
                 (avg_critical_score * 0.6 + avg_backtrack_score * 0.4)

    # ===== 2. 探索效率指标 (Exploration Efficiency) =====
    # 惩罚大面积无成功节点的区域
    # 统计不同Q值区间的节点数量和访问次数
    q_bins = defaultdict(lambda: {'nodes': 0, 'visits': 0})

    def traverse_for_efficiency(node: MCTSNode):
        if node.visit_count > 0:
            q = node.q_value
            if q < 0.1:
                bin_name = 'low_q'
            elif q < 0.3:
                bin_name = 'medium_low_q'
            elif q < 0.7:
                bin_name = 'medium_q'
            else:
                bin_name = 'high_q'

            q_bins[bin_name]['nodes'] += 1
            q_bins[bin_name]['visits'] += node.visit_count

        for child in node.children.values():
            traverse_for_efficiency(child)

    traverse_for_efficiency(root)

    total_nodes = sum(b['nodes'] for b in q_bins.values())
    total_visits = sum(b['visits'] for b in q_bins.values())

    # 无效探索 = 低Q值区域的访问占比
    low_q_ratio = q_bins['low_q']['visits'] / max(1, total_visits) if 'low_q' in q_bins else 0

    # 探索效率 = 1 - 无效探索占比（高Q值区域占比越高越好）
    high_q_ratio = q_bins.get('high_q', {}).get('visits', 0) / max(1, total_visits)
    exploration_efficiency = high_q_ratio * 2 + (1 - low_q_ratio) * 0.5
    exploration_efficiency = min(1.0, exploration_efficiency)  # 上限为1

    # ===== 3. 黄金轨迹分支均匀度 (Golden Path Branch Uniformity) =====
    # 希望分支不只是集中在浅层，深层也有足够的分支预算
    if len(golden_path_nodes) >= 2:
        # 获取每个SFT节点的分支使用情况
        branch_usage = []
        for i, node in enumerate(golden_path_nodes):
            if node.stats and node.stats.branch_budget > 0:
                usage_ratio = node.stats.expansion_count / node.stats.branch_budget
                depth_ratio = (node.stats.depth + 1) / max(1, golden_path_nodes[-1].stats.depth)
                branch_usage.append({
                    'depth_ratio': depth_ratio,
                    'usage_ratio': usage_ratio,
                    'remaining': node.stats.branch_budget - node.stats.expansion_count
                })

        if branch_usage:
            # 计算深层节点的分支使用率（权重随深度增加）
            weighted_usage = sum(
                u['usage_ratio'] * u['depth_ratio'] * (1 + u['depth_ratio'])  # 深层权重更高
                for u in branch_usage
            ) / sum(u['depth_ratio'] * (1 + u['depth_ratio']) for u in branch_usage)

            # 均匀度 = 深层使用率 / 浅层使用率（越接近1越均匀）
            shallow_usage = sum(u['usage_ratio'] for u in branch_usage if u['depth_ratio'] < 0.4) / \
                          max(1, len([u for u in branch_usage if u['depth_ratio'] < 0.4]))
            deep_usage = sum(u['usage_ratio'] for u in branch_usage if u['depth_ratio'] >= 0.4) / \
                         max(1, len([u for u in branch_usage if u['depth_ratio'] >= 0.4]))

            if shallow_usage > 0:
                uniformity = min(1.0, deep_usage / (shallow_usage + 0.1))
            else:
                uniformity = 0.5
        else:
            weighted_usage = 0
            uniformity = 0
    else:
        weighted_usage = 0
        uniformity = 0

    # ===== 4. 成功率指标 (Success Rate) =====
    # 统计成功终止节点占比
    success_nodes = [n for n in traverse_all_nodes(root) if n.is_success]
    terminal_nodes = [n for n in traverse_all_nodes(root) if n.is_terminal]

    success_rate = len(success_nodes) / max(1, len(terminal_nodes))

    # ===== 综合得分 (Composite Score) =====
    # 权重分配：信息价值40% + 探索效率30% + 均匀度20% + 成功率10%
    composite_score = (
        info_value * 0.40 +
        exploration_efficiency * 0.30 +
        uniformity * 0.20 +
        success_rate * 0.10
    )

    return {
        'composite_score': composite_score,  # 0-1，越高越好
        'info_value': info_value,  # 信息价值
        'exploration_efficiency': exploration_efficiency,  # 探索效率
        'golden_path_uniformity': uniformity,  # 黄金轨迹分支均匀度
        'success_rate': success_rate,  # 成功率
        'n_critical_nodes': len(critical_scores),  # 关键决策点数量
        'n_backtrack_nodes': len(backtrack_scores),  # 回溯节点数量
        'avg_critical_score': avg_critical_score,  # 平均关键决策得分
        'avg_backtrack_score': avg_backtrack_score,  # 平均回溯得分
        'low_q_exploration_ratio': low_q_ratio,  # 低Q值区域探索占比（越低越好）
        'golden_path_branch_usage': weighted_usage,  # 黄金轨迹分支使用率
    }


def traverse_all_nodes(root: MCTSNode):
    """遍历所有节点"""
    nodes = []
    def dfs(node):
        nodes.append(node)
        for child in node.children.values():
            dfs(child)
    dfs(root)
    return nodes


def collect_mcts_tree_data(root: MCTSNode, task_id: str, task_idx: int, golden_path_ids: List[str] = None) -> Dict[str, Any]:
    """
    收集MCTS搜索树的完整数据

    包括:
    - 所有节点的访问统计
    - Q值、先验概率
    - 完整的树结构
    - 每个节点的对话历史
    - 完整的环境输出（observation）
    - 可用动作列表
    - 黄金轨迹标记（用于可视化）

    Args:
        root: 根节点
        task_id: 任务ID
        task_idx: 任务索引
        golden_path_ids: 黄金轨迹节点的ID列表（用于可视化高亮，可选）
    """
    nodes_data = []

    def collect_node(node: MCTSNode, node_id: str = "0"):
        """递归收集节点数据"""
        # 获取完整的环境输出（不截断）
        full_observation = node.state if node.state else ""

        node_data = {
            "node_id": node_id,
            "action": node.action,  # 解析后的动作（用于执行）
            "raw_action": node.raw_action,  # 完整的 GPT 回复（包含 Thought）
            "full_action": node.raw_action if node.is_golden_path else node.action,  # 黄金路径显示完整动作
            "parsed_action": node.action,  # 明确标记为解析后的动作
            "state": full_observation[:500] if full_observation else None,  # 截断版用于快速查看
            "observation": full_observation,  # 完整的环境输出
            "available_actions": extract_available_actions(full_observation),  # 解析的可用动作
            "visit_count": node.visit_count,
            "value_sum": node.value_sum,
            "q_value": node.q_value,
            "prior": node.prior,
            "reward": node.reward,
            "is_terminal": node.is_terminal,
            "depth": node.stats.depth if node.stats else 0,
            "created_at": node.stats.created_at if node.stats else 0,
            "expanded_at": node.stats.expanded_at if node.stats else 0,
            "entropy": node.action_entropy,
            "log_prob": node.action_log_prob,
            "messages": node.messages,
            "is_golden_path": node.is_golden_path,  # 使用节点自身的标记
            "is_success": node.is_success,  # 成功标记
            "critical_score": calculate_critical_decision_score(node, alpha=0.90),  # 关键决策点评分
            "backtrack_score": calculate_backtrack_score(node, beta=0.5),  # 回溯评分
            "children": []
        }
        nodes_data.append(node_data)

        # 递归收集子节点
        for i, (action, child) in enumerate(node.children.items()):
            child_id = f"{node_id}_{i}"
            node_data["children"].append({
                "action": action,
                "child_id": child_id
            })
            collect_node(child, child_id)

    collect_node(root)

    return {
        "task_idx": task_idx,
        "task_id": task_id,
        "root_visits": root.visit_count,
        "tree_size": root.tree_size(),
        "tree_depth": root.tree_depth(),
        "golden_path_ids": golden_path_ids or [],  # 保存黄金轨迹ID列表
        "nodes": nodes_data
    }


def run_mcts_search(
    game_idx: int,
    item_id: str,
    env: AlfWorldEnvWrapper,
    model,
    config: SearchConfig,
    selection_strategy,
    verbose: bool,
    sft_trajectory: Optional[List[Tuple[str, str]]] = None,
    sft_initial_messages: Optional[List[Dict[str, str]]] = None,
    global_selection_temperature: float = 1.0
) -> Dict[str, Any]:
    """
    执行一次完整的MCTS搜索，收集搜索树数据

    流程:
    1. 重置环境获取初始观察
    2. 创建MCTS搜索器
    3. 执行一次完整的MCTS搜索 (n_simulations次迭代)
    4. 收集并返回搜索树数据

    Args:
        sft_trajectory: SFT专家轨迹，用于初始化搜索树 [(observation, action), ...]
        sft_initial_messages: SFT初始对话历史，如果提供则使用此代替环境的默认初始messages
        global_selection_temperature: 全局选择温度参数
    """
    obs = env.reset(str(game_idx))

    if verbose:
        print(f"\n[Task {game_idx}: {item_id[:60]}...]")
        print(f"Initial obs: {obs[:200]}...")
        if sft_trajectory:
            print(f"SFT trajectory: {len(sft_trajectory)} steps")
        if sft_initial_messages:
            print(f"SFT initial_messages: {len(sft_initial_messages)} messages")
        print("-" * 50)

    # 创建MCTS搜索器
    searcher = LLMMCTSSearcher(
        env=env,
        llm_model=model,
        config=config,
        selection_strategy=selection_strategy,
        verbose=verbose
    )

    # 执行一次完整的MCTS搜索
    # 注意：obs 已包含任务描述和可用动作（由 env.observe() 返回）
    # 如果提供了 sft_initial_messages，则使用它作为初始对话历史
    start_time = time.time()
    root = searcher.search(
        initial_obs=obs,
        sft_trajectory=sft_trajectory,
        initial_messages=sft_initial_messages
    )
    search_time = time.time() - start_time

    # 收集搜索树数据（包含黄金轨迹信息）
    golden_path_ids = searcher.get_golden_path_node_ids() if hasattr(searcher, 'get_golden_path_node_ids') else []
    tree_data = collect_mcts_tree_data(root, item_id, game_idx, golden_path_ids)
    tree_data["search_time"] = search_time

    # 收集每个迭代选择的节点信息
    if hasattr(searcher, 'get_selected_nodes_per_iteration'):
        tree_data["selected_nodes_per_iteration"] = searcher.get_selected_nodes_per_iteration()

    # 收集搜索统计
    strategy_name = selection_strategy.__class__.__name__ if selection_strategy else "default"
    tree_data["search_stats"] = {
        "n_simulations": config.n_simulations,
        "base_expansion_budget": config.base_expansion_budget,
        "sft_branch_budget": config.sft_branch_budget,
        "c_puct": config.c_puct,
        "temperature": config.temperature,
        "selection_strategy": strategy_name,
    }

    # 获取top actions
    if searcher:
        tree_data["top_actions"] = [
            {"action": act, "visits": visits, "q_value": q, "prior": p}
            for act, visits, q, p in searcher.get_top_actions(10)
        ]

    if verbose:
        print(f"\n[Search completed]")
        print(f"  Tree size: {tree_data['tree_size']}")
        print(f"  Tree depth: {tree_data['tree_depth']}")
        print(f"  Root visits: {tree_data['root_visits']}")
        print(f"  Search time: {search_time:.2f}s")

    # 收集所有完整轨迹（从根到终止/叶子节点）
    trajectories = collect_all_trajectories(root, item_id, game_idx)
    tree_data["trajectories"] = trajectories
    tree_data["num_trajectories"] = len(trajectories)

    if verbose:
        print(f"  Trajectories collected: {len(trajectories)}")

    return tree_data


def save_result(result: Dict[str, Any], output_dir: Path):
    """保存MCTS搜索结果"""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"task_{result['task_idx']:04d}_mcts.json"

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return filepath


def collect_all_trajectories(root: MCTSNode, task_id: str, task_idx: int) -> List[Dict[str, Any]]:
    """
    收集从根节点到所有终止节点（或叶子节点）的完整轨迹

    每个轨迹包含:
    - trajectory_id: 叶节点的ID作为轨迹标识
    - task_id: 任务ID
    - task_idx: 任务索引
    - messages: 标准messages格式对话历史
    - is_terminal: 是否终止
    - is_success: 是否成功
    - total_reward: 累积奖励
    - depth: 轨迹深度
    - leaf_node_stats: 叶节点的统计信息

    Args:
        root: MCTS根节点
        task_id: 任务ID
        task_idx: 任务索引

    Returns:
        轨迹列表
    """
    trajectories = []

    def traverse(node: MCTSNode, node_id: str = "0"):
        """递归遍历树，收集从根到叶子的完整轨迹"""
        # 如果是终止节点或叶子节点，记录完整轨迹
        if node.is_terminal or (node.is_leaf and node != root):
            trajectory = {
                "trajectory_id": node_id,
                "task_id": task_id,
                "task_idx": task_idx,
                "messages": node.messages if node.messages else [],
                "is_terminal": node.is_terminal,
                "is_success": node.is_success,
                "total_reward": node.reward,
                "depth": node.stats.depth if node.stats else 0,
                "leaf_node_stats": {
                    "visit_count": node.visit_count,
                    "q_value": node.q_value,
                    "prior": node.prior,
                    "entropy": node.action_entropy,
                }
            }
            trajectories.append(trajectory)
            return

        # 递归遍历子节点
        for i, (action, child) in enumerate(node.children.items()):
            child_id = f"{node_id}_{i}"
            traverse(child, child_id)

    traverse(root)
    return trajectories


def save_trajectories(trajectories: List[Dict[str, Any]], output_dir: Path, task_idx: int):
    """
    保存轨迹数据到独立的JSON文件

    Args:
        trajectories: 轨迹列表
        output_dir: 输出目录
        task_idx: 任务索引
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"task_traj_{task_idx:04d}.json"

    data = {
        "task_idx": task_idx,
        "num_trajectories": len(trajectories),
        "trajectories": trajectories
    }

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return filepath


def main():
    parser = argparse.ArgumentParser(description="LLM-based MCTS Data Collection")
    parser.add_argument("--model_type", default="openai", choices=["openai", "vllm"])
    parser.add_argument("--model_name", default="deepseek/deepseek-v3.2-exp")
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--task_start", type=int, default=0)
    parser.add_argument("--task_end", type=int, default=1)
    parser.add_argument("--n_simulations", type=int, default=50, help="MCTS模拟次数（迭代次数）")
    parser.add_argument("--n_actions", type=int, default=5, help="每次扩展生成的动作数（非SFT节点使用，带深度衰减）")
    parser.add_argument("--sft_branch_budget", type=float, default=20.0, help="SFT轨迹节点总分支预算（基于所有SFT节点熵总和归一化分配，默认20）")
    parser.add_argument("--base_expansion_budget", type=int, default=5, help="非SFT节点的基础扩展预算（默认5）")
    parser.add_argument("--sft_distance_penalty", type=float, default=0.5, help="SFT距离惩罚系数，节点距最近SFT祖先越远被选中概率越低，0表示不启用（默认0.5）")
    parser.add_argument("--c_puct", type=float, default=1.414)
    parser.add_argument("--use_puct", action="store_true")
    parser.add_argument("--selection_strategy", default="uct",
                       choices=["uct", "puct", "random_puct", "greedy", "epsilon_greedy"],
                       help="选择策略: uct=标准UCT, puct=结合先验概率, random_puct=基于概率分布的PUCT随机选择, greedy=贪婪, epsilon_greedy=epsilon-贪婪")
    parser.add_argument("--epsilon", type=float, default=0.1,
                       help="Epsilon-greedy策略的epsilon值 (默认: 0.1)")
    parser.add_argument("--selection_temperature", type=float, default=1.0,
                       help="RandomPUCT选择策略的温度参数，越高越随机 (默认: 1.0)")
    parser.add_argument("--global_selection_temperature", type=float, default=1.0,
                       help="全局选择温度参数，当局部搜索失败时用于从所有可扩展节点中选择 (默认: 1.0)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=500, help="LLM生成最大token数")
    parser.add_argument("--max_depth", type=int, default=30, help="MCTS最大搜索深度")
    parser.add_argument("--env_server", default="http://127.0.0.1:36003")
    parser.add_argument("--mapping_file", default=None)
    parser.add_argument("--dataset_file", default=None)
    parser.add_argument("--use_sft", action="store_true", help="使用数据集作为SFT轨迹初始化MCTS树")
    parser.add_argument("--output_dir", default="./mcts_results")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # 从环境变量获取API配置
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    api_base = os.environ.get("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1")

    if not api_key and args.model_type == "openai":
        print("[Error] 请设置环境变量 OPENROUTER_API_KEY")
        return

    if args.task_start >= args.task_end:
        print(f"[Error] task_start ({args.task_start}) >= task_end ({args.task_end})")
        return

    # 加载数据集
    dataset_items = None
    if args.dataset_file:
        dataset_items = load_dataset(args.dataset_file, args.task_start, args.task_end)
        if not dataset_items:
            print("[-] 数据集加载失败")
            return
        print(f"[+] 加载了 {len(dataset_items)} 个任务")

    print(f"\nModel: {args.model_type}/{args.model_name or args.model_path}")
    print(f"Tasks: {args.task_start} ~ {args.task_end-1}")
    print(f"MCTS: {args.n_simulations} simulations, {args.n_actions} actions/expansion")
    print(f"Strategy: {args.selection_strategy} (c_puct={args.c_puct})")
    if args.selection_strategy == "epsilon_greedy":
        print(f"Epsilon: {args.epsilon}")
    if args.selection_strategy == "random_puct":
        print(f"Selection temperature: {args.selection_temperature}")
    print(f"Global selection temperature: {args.global_selection_temperature}")
    print("-" * 50)

    # 初始化模型
    print("[*] Initializing model...")
    if args.model_type == "vllm":
        model = VLLMModel(model_name_or_path=args.model_path)
    else:
        model = APILLMModel(
            model_name_or_path=args.model_name, api_type=args.model_type,
            api_key=api_key, api_base=api_base, timeout=120
        )
    if not model.initialize():
        print("[-] Model init failed")
        return
    print("[+] Model ready")

    # 初始化环境
    print("[*] Initializing environment...")
    env_config = AlfWorldConfig(env_server_base=args.env_server, timeout=300)
    if args.mapping_file:
        env_config.mapping_file = args.mapping_file
    if args.dataset_file:
        env_config.dataset_file = args.dataset_file
    env = AlfWorldEnvWrapper(env_config)
    if not env.initialize():
        print("[-] Env init failed. Is server running?")
        return
    print("[+] Environment ready")

    # MCTS配置
    search_config = SearchConfig(
        n_simulations=args.n_simulations,
        sft_branch_budget=args.sft_branch_budget,
        base_expansion_budget=args.base_expansion_budget,
        sft_distance_penalty=args.sft_distance_penalty,
        max_depth=args.max_depth,
        c_puct=args.c_puct,
        temperature=args.temperature,
    )

    # 创建选择策略
    selection_strategy = None
    if args.selection_strategy == "uct":
        selection_strategy = UCTSelection(c_puct=args.c_puct)
    elif args.selection_strategy == "puct":
        selection_strategy = PUCTSelection(c_puct=args.c_puct)
    elif args.selection_strategy == "greedy":
        selection_strategy = GreedySelection()
    elif args.selection_strategy == "epsilon_greedy":
        selection_strategy = EpsilonGreedySelection(
            epsilon=args.epsilon,
            use_uct=True,
            c_puct=args.c_puct
        )
    elif args.selection_strategy == "random_puct":
        selection_strategy = RandomPUCTSelection(
            c_puct=args.c_puct,
            temperature=args.selection_temperature
        )

    if selection_strategy:
        print(f"[+] Selection strategy: {selection_strategy.__class__.__name__}")

    mappings = env.mappings if dataset_items else None

    # 运行任务
    print(f"\n[*] Running MCTS searches...")
    results = []

    for i in range(args.task_end - args.task_start):
        task_idx = args.task_start + i
        try:
            if dataset_items and i < len(dataset_items):
                item_id = dataset_items[i].get("item_id", f"task_{task_idx}")
                game_idx = get_game_idx(item_id, mappings)
                if game_idx == -1:
                    print(f"[-] Task {task_idx}: 无法找到游戏索引")
                    continue
            else:
                game_idx = task_idx
                item_id = env.mappings[task_idx]['task_type'] + '_trial_' + env.mappings[task_idx]['task_id'] \
                          if task_idx < len(env.mappings) else str(task_idx)

            # 如果使用SFT，提取轨迹和初始messages
            sft_initial_messages = None
            sft_trajectory = None
            if args.use_sft and dataset_items and i < len(dataset_items):
                sft_initial_messages, sft_trajectory = extract_sft_trajectory(dataset_items[i])
                if args.verbose:
                    print(f"  [SFT] Extracted trajectory with {len(sft_trajectory)} steps, "
                          f"initial_messages has {len(sft_initial_messages)} messages")

            # 执行一次MCTS搜索
            result = run_mcts_search(
                game_idx, item_id, env, model, search_config, selection_strategy, args.verbose,
                sft_trajectory=sft_trajectory,
                sft_initial_messages=sft_initial_messages,
                global_selection_temperature=args.global_selection_temperature
            )
            results.append(result)

            # 保存结果
            output_file = save_result(result, Path(args.output_dir))

            # 保存轨迹数据（独立文件）
            if "trajectories" in result:
                traj_file = save_trajectories(result["trajectories"], Path(args.output_dir), task_idx)
                print(f"  Task {task_idx}: Tree size={result['tree_size']}, "
                      f"Depth={result['tree_depth']}, Trajectories={result['num_trajectories']}, Time={result['search_time']:.1f}s")
                print(f"  Saved tree to: {output_file}")
                print(f"  Saved trajectories to: {traj_file}")
            else:
                print(f"  Task {task_idx}: Tree size={result['tree_size']}, "
                      f"Depth={result['tree_depth']}, Time={result['search_time']:.1f}s")
                print(f"  Saved to: {output_file}")

        except Exception as e:
            print(f"[-] Task {task_idx} failed: {e}")
            import traceback
            traceback.print_exc()

    # 总结
    if results:
        total = len(results)
        total_time = sum(r['search_time'] for r in results)
        total_nodes = sum(r['tree_size'] for r in results)

        print(f"\n{'='*60}")
        print("MCTS Data Collection Summary")
        print(f"{'='*60}")
        print(f"Tasks: {total}")
        print(f"Total search time: {total_time:.2f}s")
        print(f"Avg search time: {total_time/total:.2f}s")
        print(f"Total nodes collected: {total_nodes}")
        print(f"Avg nodes per tree: {total_nodes/total:.0f}")
        print(f"Output: {args.output_dir}")
        print(f"{'='*60}")

    model.close()
    env.close()


if __name__ == "__main__":
    main()
