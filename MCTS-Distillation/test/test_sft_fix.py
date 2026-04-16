#!/usr/bin/env python3
"""
测试 SFT 轨迹构建修复
验证：
1. SFT 轨迹能否获得最终奖励
2. 动作格式是否正确
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple

sys.path.insert(0, str(Path(__file__).parent))
from mcts_llm import (
    AlfWorldEnvWrapper, AlfWorldConfig,
    LLMMCTSSearcher, SearchConfig,
    APILLMModel,
)


def extract_sft_trajectory(item: dict) -> Tuple[List[Dict[str, str]], List[Tuple[str, str]]]:
    """从AgentGym数据格式中提取SFT轨迹和初始messages"""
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


def test_sft_trajectory(
    env: AlfWorldEnvWrapper,
    model,
    game_idx: int,
    item_id: str,
    sft_initial_messages: List[Dict[str, str]],
    sft_trajectory: List[Tuple[str, str]],
    verbose: bool = True
):
    """测试 SFT 轨迹构建"""

    print(f"\n{'='*70}")
    print(f"Testing SFT Trajectory Build")
    print(f"{'='*70}")
    print(f"Item ID: {item_id}")
    print(f"Game Index: {game_idx}")
    print(f"Trajectory Length: {len(sft_trajectory)} steps")
    print(f"{'='*70}\n")

    # 重置环境
    obs = env.reset(str(game_idx))

    # 创建 MCTS 搜索器
    search_config = SearchConfig(
        n_simulations=0,  # 不进行 MCTS 搜索，只构建 SFT 树
        n_actions_per_expansion=0,
        max_depth=50,
    )

    searcher = LLMMCTSSearcher(
        env=env,
        llm_model=model,
        config=search_config,
        verbose=verbose
    )

    # 执行搜索（只构建 SFT 树）
    root = searcher.search(
        initial_obs=obs,
        sft_trajectory=sft_trajectory,
        initial_messages=sft_initial_messages
    )

    # 检查结果
    print(f"\n{'='*70}")
    print(f"Results")
    print(f"{'='*70}")
    print(f"Tree size: {root.tree_size()}")
    print(f"Tree depth: {root.tree_depth()}")
    print(f"Golden path nodes: {len(searcher.golden_path_nodes)}")

    # 遍历黄金路径，检查奖励
    print(f"\nGolden Path:")
    for i, node in enumerate(searcher.golden_path_nodes):
        if i == 0:
            print(f"  Node {i} (root): reward=0.0, done=False")
        else:
            action_preview = node.action[:50] if node.action else "None"
            print(f"  Node {i}: action='{action_preview}...', "
                  f"reward={node.reward:.2f}, done={node.is_terminal}, "
                  f"is_success={node.is_success}")

    # 检查最后一个节点
    last_node = searcher.golden_path_nodes[-1]
    print(f"\n{'='*70}")
    if last_node.is_terminal and last_node.reward > 0:
        print(f"✓ SUCCESS: Final reward = {last_node.reward:.2f}")
        print(f"✓ Trajectory completed successfully!")
        return True
    elif last_node.is_terminal:
        print(f"✗ FAILED: Final reward = {last_node.reward:.2f} (terminal but no reward)")
        return False
    else:
        print(f"✗ FAILED: Trajectory not completed (not terminal)")
        print(f"  Last node: reward={last_node.reward:.2f}, done={last_node.is_terminal}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Test SFT Trajectory Fix")
    parser.add_argument("--json_file", default="/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v3/alfworld_train.json")
    parser.add_argument("--env_server", default="http://127.0.0.1:36003")
    parser.add_argument("--n_samples", type=int, default=3, help="测试样本数")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # 加载数据集
    print(f"[*] Loading dataset from {args.json_file}")
    with open(args.json_file, 'r') as f:
        data = json.load(f)
    print(f"[+] Loaded {len(data)} items")

    # 初始化环境
    print("[*] Initializing environment...")
    env_config = AlfWorldConfig(env_server_base=args.env_server, timeout=300)
    env = AlfWorldEnvWrapper(env_config)
    if not env.initialize():
        print("[-] Environment initialization failed")
        return
    print(f"[+] Environment ready with {len(env.mappings)} mappings")

    # 创建一个 mock 模型（只用于 SFT 树构建，不需要真实的 LLM）
    print("[*] Creating mock model...")

    # 创建一个简单的 mock 模型类
    class MockModel:
        def initialize(self):
            return True

        def compute_logprob(self, messages, response):
            # 返回模拟的概率统计
            return {
                "log_prob": -1.0,
                "entropy": 0.5,
                "length_normalized_prior": 0.8,
            }

        def close(self):
            pass

    model = MockModel()
    print("[+] Mock model ready")

    # 测试前 n 个样本
    results = []
    for i in range(min(args.n_samples, len(data))):
        item = data[i]
        item_id = item.get("item_id", f"task_{i}")

        # 获取游戏索引
        game_idx = get_game_idx(item_id, env.mappings)
        if game_idx == -1:
            print(f"[-] Cannot find game index for {item_id}")
            continue

        # 提取 SFT 轨迹
        sft_initial_messages, sft_trajectory = extract_sft_trajectory(item)
        if not sft_trajectory:
            print(f"[-] No trajectory found for {item_id}")
            continue

        # 测试
        try:
            success = test_sft_trajectory(
                env, model, game_idx, item_id,
                sft_initial_messages, sft_trajectory,
                verbose=args.verbose
            )
            results.append((item_id, success))
        except Exception as e:
            print(f"[-] Error testing {item_id}: {e}")
            import traceback
            traceback.print_exc()
            results.append((item_id, False))

    # 总结
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    total = len(results)
    success_count = sum(1 for _, s in results if s)
    print(f"Total tested: {total}")
    print(f"Successful: {success_count}/{total} ({100*success_count/total:.1f}%)")
    print(f"Failed: {total - success_count}/{total}")

    if success_count < total:
        print(f"\nFailed cases:")
        for item_id, success in results:
            if not success:
                print(f"  - {item_id}")

    print(f"{'='*70}")

    # 清理
    model.close()
    env.close()


if __name__ == "__main__":
    main()
