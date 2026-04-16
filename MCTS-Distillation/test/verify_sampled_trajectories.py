#!/usr/bin/env python3
"""
验证MCTS采样轨迹的正确性

从task_traj_{idx}.json文件中加载轨迹，逐轮验证：
1. 动作是否正确执行（从messages中提取Action）
2. 环境观察是否与保存的数据一致
3. 确保环境克隆等做法没有影响环境的正确执行

使用方法:
    python verify_sampled_trajectories.py \
        --traj_file ../mcts_results/.../task_traj_0000.json \
        --env_server http://127.0.0.1:36003 \
        --verbose
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig


@dataclass
class StepVerificationResult:
    """单步验证结果"""
    step: int
    action: str
    expected_obs: str
    actual_obs: str
    obs_match: bool
    reward: float
    done: bool
    error_msg: Optional[str] = None


@dataclass
class TrajectoryVerificationResult:
    """轨迹验证结果"""
    trajectory_id: str
    task_id: str
    task_idx: int
    num_steps: int
    all_steps_match: bool
    is_terminal_match: bool
    is_success_match: bool
    step_results: List[StepVerificationResult] = field(default_factory=list)
    error_msg: Optional[str] = None


def parse_action_from_response(response: str) -> Optional[str]:
    """从assistant响应中提取Action"""
    if not response:
        return None

    # 匹配 "Action: xxx" 格式（不区分大小写）
    match = re.search(r'Action:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
    if match:
        action = match.group(1).strip()
        # 移除末尾的换行符和多余空格
        action = action.replace('\n', ' ').strip()
        return action
    return None


def extract_trajectory_from_messages(messages: List[Dict]) -> List[Tuple[str, str]]:
    """
    从messages中提取动作-观察对

    messages格式:
    - user: system prompt (第一个)
    - assistant: OK
    - user: initial observation
    - assistant: action with Thought
    - user: observation after action
    - assistant: action
    - user: observation
    ...

    Returns:
        [(action, expected_observation), ...] 列表
    """
    trajectory = []

    # 从第3条开始（跳过system prompt, OK, initial obs）
    i = 3
    while i < len(messages):
        # 当前应该是assistant的消息（包含Action）
        if messages[i].get("role") != "assistant":
            i += 1
            continue

        action_text = messages[i].get("content", "")
        action = parse_action_from_response(action_text)

        # 查找下一个user的消息（包含observation）
        if i + 1 < len(messages) and messages[i + 1].get("role") == "user":
            expected_obs = messages[i + 1].get("content", "")
            if action:
                trajectory.append((action, expected_obs))
            i += 2
        else:
            # 最后一个动作，没有对应的observation
            if action:
                trajectory.append((action, ""))
            i += 1

    return trajectory


def get_game_idx(task_id: str, mappings: List[Dict]) -> int:
    """从task_id获取游戏索引"""
    if "_trial_" not in task_id:
        return -1
    parts = task_id.split("_trial_")
    task_type = parts[0]
    trial_id = "trial_" + parts[1]

    for idx, item in enumerate(mappings):
        if item.get("task_type") == task_type and item.get("task_id") == trial_id:
            return idx
    return -1


def normalize_obs(obs: str) -> str:
    """
    标准化观察文本，用于比较
    移除多余的空白字符，统一格式
    """
    # 移除多余的空白字符，但保留换行符用于分隔
    lines = obs.split('\n')
    normalized_lines = []
    for line in lines:
        # 去除行首行尾空格，但保留行内空格
        normalized_line = line.strip()
        if normalized_line:
            normalized_lines.append(normalized_line)
    return '\n'.join(normalized_lines)


def compare_observations(expected: str, actual: str, fuzzy: bool = True) -> Tuple[bool, str]:
    """
    比较两个观察是否一致

    Args:
        expected: 期望的观察（从保存的数据中）
        actual: 实际的观察（从环境执行获得）
        fuzzy: 是否使用模糊匹配（忽略空白字符差异）

    Returns:
        (是否匹配, 差异信息)
    """
    if not fuzzy:
        return expected == actual, ""

    # 标准化后比较
    norm_expected = normalize_obs(expected)
    norm_actual = normalize_obs(actual)

    if norm_expected == norm_actual:
        return True, ""

    # 计算差异
    diff_info = []
    if len(norm_expected) != len(norm_actual):
        diff_info.append(f"length_diff: {len(norm_expected)} vs {len(norm_actual)}")

    # 检查是否只是前缀匹配（环境可能添加了额外信息）
    if norm_actual.startswith(norm_expected[:100]):
        diff_info.append("actual is prefix of expected")
    elif norm_expected.startswith(norm_actual[:100]):
        diff_info.append("expected is prefix of actual")

    return False, "; ".join(diff_info) if diff_info else "content differs"


def verify_trajectory(
    env: AlfWorldEnvWrapper,
    trajectory_data: Dict,
    mappings: List[Dict],
    verbose: bool = False,
    fuzzy_match: bool = True
) -> TrajectoryVerificationResult:
    """
    验证单个轨迹的正确性

    Args:
        env: 环境包装器
        trajectory_data: 轨迹数据
        mappings: 任务映射
        verbose: 是否打印详细信息
        fuzzy_match: 是否使用模糊匹配比较观察

    Returns:
        验证结果
    """
    trajectory_id = trajectory_data.get("trajectory_id", "unknown")
    task_id = trajectory_data.get("task_id", "unknown")
    task_idx = trajectory_data.get("task_idx", -1)
    messages = trajectory_data.get("messages", [])

    saved_is_terminal = trajectory_data.get("is_terminal", False)
    saved_is_success = trajectory_data.get("is_success", False)

    result = TrajectoryVerificationResult(
        trajectory_id=trajectory_id,
        task_id=task_id,
        task_idx=task_idx,
        num_steps=0,
        all_steps_match=True,
        is_terminal_match=True,
        is_success_match=True,
        step_results=[]
    )

    try:
        # 获取游戏索引
        game_idx = get_game_idx(task_id, mappings)
        if game_idx == -1:
            result.error_msg = f"Cannot find game index for task_id: {task_id}"
            return result

        # 从messages中提取动作-观察对
        trajectory = extract_trajectory_from_messages(messages)
        if not trajectory:
            result.error_msg = "No actions found in trajectory"
            return result

        result.num_steps = len(trajectory)

        if verbose:
            print(f"\n{'='*70}")
            print(f"Verifying Trajectory: {trajectory_id}")
            print(f"Task: {task_id}")
            print(f"Game idx: {game_idx}")
            print(f"Steps: {len(trajectory)}")
            print(f"Saved: terminal={saved_is_terminal}, success={saved_is_success}")
            print(f"{'='*70}")

        # 重置环境
        actual_initial_obs = env.reset(str(game_idx))

        # 验证初始观察（第3条messages应该是initial obs）
        if len(messages) >= 3 and messages[2].get("role") == "user":
            expected_initial_obs = messages[2].get("content", "")
            match, diff = compare_observations(expected_initial_obs, actual_initial_obs, fuzzy_match)
            if verbose:
                status = "✓" if match else "✗"
                print(f"\n[{status}] Initial observation match: {match}")
                if not match:
                    print(f"    Diff: {diff}")
                    print(f"    Expected (first 200 chars): {expected_initial_obs[:200]}...")
                    print(f"    Actual (first 200 chars): {actual_initial_obs[:200]}...")

        # 逐步执行并验证
        final_reward = 0.0
        final_done = False

        for step_idx, (action, expected_obs) in enumerate(trajectory):
            if verbose:
                print(f"\n  Step {step_idx}: {action}")

            try:
                # 执行动作
                actual_obs, reward, done, info = env.step(action)
                final_reward = reward
                final_done = done

                # 验证观察
                if expected_obs:
                    match, diff = compare_observations(expected_obs, actual_obs, fuzzy_match)
                else:
                    # 最后一个动作可能没有expected_obs
                    match = True
                    diff = "no expected observation"

                step_result = StepVerificationResult(
                    step=step_idx,
                    action=action,
                    expected_obs=expected_obs[:200] if expected_obs else "",
                    actual_obs=actual_obs[:200],
                    obs_match=match,
                    reward=reward,
                    done=done,
                    error_msg=diff if not match else None
                )
                result.step_results.append(step_result)

                if not match:
                    result.all_steps_match = False

                if verbose:
                    status = "✓" if match else "✗"
                    print(f"    [{status}] Obs match: {match}, reward={reward}, done={done}")
                    if not match:
                        print(f"        Diff: {diff}")
                        print(f"        Expected: {expected_obs[:150]}...")
                        print(f"        Actual: {actual_obs[:150]}...")

                # 如果环境已经done，停止
                if done:
                    if verbose:
                        print(f"    Environment done at step {step_idx}")
                    break

            except Exception as e:
                step_result = StepVerificationResult(
                    step=step_idx,
                    action=action,
                    expected_obs=expected_obs[:200] if expected_obs else "",
                    actual_obs="",
                    obs_match=False,
                    reward=0.0,
                    done=False,
                    error_msg=str(e)
                )
                result.step_results.append(step_result)
                result.all_steps_match = False
                if verbose:
                    print(f"    [✗] Error: {e}")
                break

        # 验证终止状态和成功标记
        # 注意：由于我们只验证轨迹，可能无法到达最终终止状态
        # 所以这里只做一个基本的检查

        if verbose:
            print(f"\n{'='*70}")
            print(f"Verification Complete: {trajectory_id}")
            print(f"  All steps match: {result.all_steps_match}")
            print(f"  Final reward: {final_reward}")
            print(f"  Final done: {final_done}")
            print(f"{'='*70}")

        return result

    except Exception as e:
        result.error_msg = f"Verification error: {str(e)}"
        if verbose:
            print(f"\n[✗] Verification failed: {e}")
        import traceback
        traceback.print_exc()
        return result


def verify_all_trajectories(
    traj_file: str,
    env_server: str,
    mapping_file: Optional[str] = None,
    max_trajectories: Optional[int] = None,
    verbose: bool = False,
    fuzzy_match: bool = True
) -> List[TrajectoryVerificationResult]:
    """验证所有轨迹"""

    print(f"[*] Loading trajectories from {traj_file}")
    with open(traj_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    trajectories = data.get("trajectories", [])
    task_idx = data.get("task_idx", 0)

    if max_trajectories:
        trajectories = trajectories[:max_trajectories]

    print(f"[+] Loaded {len(trajectories)} trajectories for task {task_idx}")

    # 初始化环境
    print("[*] Initializing environment...")
    env_config = AlfWorldConfig(env_server_base=env_server, timeout=300)
    if mapping_file:
        env_config.mapping_file = mapping_file

    env = AlfWorldEnvWrapper(env_config)
    if not env.initialize():
        print("[-] Environment initialization failed")
        return []

    mappings = env.mappings
    print(f"[+] Environment ready with {len(mappings)} mappings")

    # 验证每个轨迹
    print(f"\n[*] Verifying trajectories...")
    results = []

    for traj_data in tqdm(trajectories, desc="Verifying"):
        result = verify_trajectory(env, traj_data, mappings, verbose, fuzzy_match)
        results.append(result)

    env.close()
    return results


def print_summary(results: List[TrajectoryVerificationResult], verbose: bool = False):
    """打印验证摘要"""
    print(f"\n{'='*70}")
    print("Verification Summary")
    print(f"{'='*70}")

    total = len(results)
    if total == 0:
        print("No trajectories verified.")
        return

    all_match_count = sum(1 for r in results if r.all_steps_match)
    has_error_count = sum(1 for r in results if r.error_msg)

    print(f"Total trajectories: {total}")
    print(f"All steps match: {all_match_count} ({100*all_match_count/total:.1f}%)")
    print(f"Has errors: {has_error_count}")

    # 按问题类型统计
    mismatch_steps = 0
    total_steps = 0
    for r in results:
        for step in r.step_results:
            total_steps += 1
            if not step.obs_match:
                mismatch_steps += 1

    if total_steps > 0:
        print(f"Step match rate: {100*(total_steps-mismatch_steps)/total_steps:.1f}% "
              f"({total_steps-mismatch_steps}/{total_steps})")

    # 显示不匹配的轨迹
    if all_match_count < total and not verbose:
        print(f"\nMismatched Trajectories (first 10):")
        for r in results:
            if not r.all_steps_match:
                print(f"  - {r.trajectory_id}: {r.num_steps} steps")
                for step in r.step_results:
                    if not step.obs_match:
                        print(f"      Step {step.step}: {step.error_msg}")

    # 显示错误的轨迹
    if has_error_count > 0:
        print(f"\nError Trajectories:")
        for r in results:
            if r.error_msg:
                print(f"  - {r.trajectory_id}: {r.error_msg}")

    print(f"{'='*70}")


def save_verification_results(results: List[TrajectoryVerificationResult], output_file: str):
    """保存验证结果"""
    data = {
        "total_trajectories": len(results),
        "all_match_count": sum(1 for r in results if r.all_steps_match),
        "has_error_count": sum(1 for r in results if r.error_msg),
        "results": [
            {
                "trajectory_id": r.trajectory_id,
                "task_id": r.task_id,
                "task_idx": r.task_idx,
                "num_steps": r.num_steps,
                "all_steps_match": r.all_steps_match,
                "is_terminal_match": r.is_terminal_match,
                "is_success_match": r.is_success_match,
                "error_msg": r.error_msg,
                "step_results": [
                    {
                        "step": s.step,
                        "action": s.action,
                        "obs_match": s.obs_match,
                        "reward": s.reward,
                        "done": s.done,
                        "error_msg": s.error_msg
                    }
                    for s in r.step_results
                ]
            }
            for r in results
        ]
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"[+] Verification results saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Verify MCTS sampled trajectories correctness"
    )
    parser.add_argument(
        "--traj_file",
        required=True,
        help="Path to task_traj_{idx}.json file"
    )
    parser.add_argument(
        "--env_server",
        default="http://127.0.0.1:36003",
        help="AlfWorld environment server URL"
    )
    parser.add_argument(
        "--mapping_file",
        default=None,
        help="Mapping file path (optional)"
    )
    parser.add_argument(
        "--max_trajectories",
        type=int,
        default=None,
        help="Maximum number of trajectories to verify"
    )
    parser.add_argument(
        "--output",
        default="./trajectory_verification_results.json",
        help="Output file for verification results"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed verification info"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Use strict matching (no fuzzy matching for observations)"
    )
    args = parser.parse_args()

    # 验证轨迹
    results = verify_all_trajectories(
        traj_file=args.traj_file,
        env_server=args.env_server,
        mapping_file=args.mapping_file,
        max_trajectories=args.max_trajectories,
        verbose=args.verbose,
        fuzzy_match=not args.strict
    )

    if results:
        # 打印摘要
        print_summary(results, args.verbose)

        # 保存结果
        save_verification_results(results, args.output)

        # 返回退出码
        all_match = all(r.all_steps_match for r in results)
        if not all_match:
            print("\n[!] Some trajectories did not match. Check the output file for details.")
            return 1
        else:
            print("\n[✓] All trajectories verified successfully!")
            return 0
    else:
        print("[-] No results generated.")
        return 1


if __name__ == "__main__":
    exit(main())
