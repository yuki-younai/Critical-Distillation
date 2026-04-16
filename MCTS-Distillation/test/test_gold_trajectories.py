#!/usr/bin/env python3
"""
测试AgentGym黄金数据轨迹是否最终都能获得奖励
重放alfworld_train.json中的轨迹，验证每个轨迹是否能成功完成
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig


@dataclass
class TrajectoryResult:
    """轨迹测试结果"""
    item_id: str
    task_type: str
    task_id: str
    game_idx: int
    n_actions: int
    success: bool
    final_reward: float
    error_msg: Optional[str] = None


def parse_action_from_response(response: str) -> Optional[str]:
    """从GPT响应中提取Action"""
    # 匹配 "Action: xxx" 格式
    match = re.search(r'Action:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if match:
        action = match.group(1).strip()
        # 移除末尾的换行符和多余空格
        action = action.replace('\n', ' ').strip()
        return action
    return None


def extract_actions_from_trajectory(conversations: List[Dict]) -> List[str]:
    """从对话历史中提取动作序列"""
    actions = []
    for msg in conversations:
        if msg.get("from") == "gpt" and msg.get("loss") == True:
            action = parse_action_from_response(msg.get("value", ""))
            if action:
                actions.append(action)
    return actions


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


def replay_trajectory(
    env: AlfWorldEnvWrapper,
    game_idx: int,
    item_id: str,
    actions: List[str],
    verbose: bool = False
) -> TrajectoryResult:
    """重放单个轨迹"""

    # 解析item_id获取任务信息
    task_type = item_id.split("_trial_")[0] if "_trial_" in item_id else "unknown"
    task_id = "trial_" + item_id.split("_trial_")[1] if "_trial_" in item_id else "unknown"

    try:
        # 重置环境
        obs = env.reset(str(game_idx))

        if verbose:
            print(f"\n{'='*60}")
            print(f"Testing: {item_id}")
            print(f"Game idx: {game_idx}")
            print(f"Actions: {len(actions)}")
            print(f"{'='*60}")
            print(f"Initial obs: {obs[:200]}...")

        final_reward = 0.0
        done = False

        # 执行动作序列
        for i, action in enumerate(actions):
            if done:
                if verbose:
                    print(f"  Step {i}: Environment already done, stopping early")
                break

            if verbose:
                print(f"  Step {i}: {action}")

            obs, reward, done, info = env.step(action)
            final_reward = reward

            if verbose:
                print(f"    -> reward={reward}, done={done}")
                if done:
                    print(f"    -> Final observation: {obs[:200]}...")

        success = final_reward > 0

        if verbose:
            print(f"\nResult: {'SUCCESS' if success else 'FAIL'}")
            print(f"Final reward: {final_reward}")

        return TrajectoryResult(
            item_id=item_id,
            task_type=task_type,
            task_id=task_id,
            game_idx=game_idx,
            n_actions=len(actions),
            success=success,
            final_reward=final_reward
        )

    except Exception as e:
        if verbose:
            print(f"\nError: {e}")
        return TrajectoryResult(
            item_id=item_id,
            task_type=task_type,
            task_id=task_id,
            game_idx=game_idx,
            n_actions=len(actions),
            success=False,
            final_reward=0.0,
            error_msg=str(e)
        )


def load_trajectories(json_file: str, max_samples: Optional[int] = None) -> List[Dict]:
    """加载轨迹数据"""
    print(f"[*] Loading trajectories from {json_file}")

    # 处理Windows换行符
    with open(json_file, 'r', encoding='utf-8', newline='') as f:
        content = f.read()

    # 解析JSON
    data = json.loads(content)

    if max_samples:
        data = data[:max_samples]

    print(f"[+] Loaded {len(data)} trajectories")
    return data


def test_trajectories(
    env: AlfWorldEnvWrapper,
    trajectories: List[Dict],
    mappings: List[Dict],
    verbose: bool = False
) -> List[TrajectoryResult]:
    """测试所有轨迹"""
    results = []

    for traj in tqdm(trajectories, desc="Testing trajectories"):
        item_id = traj.get("item_id", "")
        conversations = traj.get("conversations", [])

        # 获取游戏索引
        game_idx = get_game_idx(item_id, mappings)
        if game_idx == -1:
            print(f"[-] Warning: Cannot find game index for {item_id}")
            continue

        # 提取动作序列
        actions = extract_actions_from_trajectory(conversations)
        if not actions:
            print(f"[-] Warning: No actions found for {item_id}")
            continue

        # 重放轨迹
        result = replay_trajectory(env, game_idx, item_id, actions, verbose)
        results.append(result)

    return results


def print_summary(results: List[TrajectoryResult]):
    """打印测试摘要"""
    print(f"\n{'='*70}")
    print("Test Summary")
    print(f"{'='*70}")

    total = len(results)
    success_count = sum(1 for r in results if r.success)
    failed_count = total - success_count
    error_count = sum(1 for r in results if r.error_msg)

    print(f"Total trajectories tested: {total}")
    print(f"Successful: {success_count} ({100*success_count/total:.1f}%)")
    print(f"Failed: {failed_count} ({100*failed_count/total:.1f}%)")
    print(f"Errors: {error_count}")

    # 按任务类型统计
    task_types = {}
    for r in results:
        task_types.setdefault(r.task_type, {"total": 0, "success": 0})
        task_types[r.task_type]["total"] += 1
        if r.success:
            task_types[r.task_type]["success"] += 1

    print(f"\nBy Task Type:")
    for task_type, stats in sorted(task_types.items()):
        rate = 100 * stats["success"] / stats["total"]
        print(f"  {task_type:40s}: {stats['success']:3d}/{stats['total']:3d} ({rate:5.1f}%)")

    # 失败的案例
    if failed_count > 0:
        print(f"\nFailed Cases (first 10):")
        for r in results:
            if not r.success and not r.error_msg:
                print(f"  - {r.item_id[:60]}... reward={r.final_reward}")

    # 错误的案例
    if error_count > 0:
        print(f"\nError Cases:")
        for r in results:
            if r.error_msg:
                print(f"  - {r.item_id[:60]}... error={r.error_msg}")

    print(f"{'='*70}")


def save_results(results: List[TrajectoryResult], output_file: str):
    """保存详细结果"""
    data = [
        {
            "item_id": r.item_id,
            "task_type": r.task_type,
            "task_id": r.task_id,
            "game_idx": r.game_idx,
            "n_actions": r.n_actions,
            "success": r.success,
            "final_reward": r.final_reward,
            "error_msg": r.error_msg
        }
        for r in results
    ]

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"[+] Detailed results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Test Gold Trajectories")
    parser.add_argument("--json_file", default="/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v3/alfworld_train.json")
    parser.add_argument("--env_server", default="http://127.0.0.1:36003")
    parser.add_argument("--mapping_file", default=None)
    parser.add_argument("--max_samples", type=int, default=1)
    parser.add_argument("--output", default="./gold_trajectory_test_results.json")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # 加载轨迹
    trajectories = load_trajectories(args.json_file, args.max_samples)

    # 初始化环境
    print("[*] Initializing environment...")
    env_config = AlfWorldConfig(env_server_base=args.env_server, timeout=300)
    if args.mapping_file:
        env_config.mapping_file = args.mapping_file

    env = AlfWorldEnvWrapper(env_config)
    if not env.initialize():
        print("[-] Environment initialization failed")
        return

    mappings = env.mappings
    print(f"[+] Environment ready with {len(mappings)} mappings")

    # 测试轨迹
    print("\n[*] Testing trajectories...")
    results = test_trajectories(env, trajectories, mappings, args.verbose)

    # 打印摘要
    print_summary(results)

    # 保存结果
    save_results(results, args.output)

    # 清理
    env.close()


if __name__ == "__main__":
    main()
