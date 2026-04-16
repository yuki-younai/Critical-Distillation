#!/usr/bin/env python3
"""
简单测试脚本 - 使用 DeepSeek API 执行一次MCTS搜索并收集树数据
"""

import sys
import json
import time
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from mcts_llm import (
    APILLMModel,
    LLMMCTSSearcher,
    SearchConfig,
    AlfWorldEnvWrapper,
    AlfWorldConfig,
    UCTSelection, PUCTSelection, GreedySelection, EpsilonGreedySelection,
)


def collect_mcts_tree_data(root, task_id, task_idx):
    """收集MCTS搜索树数据"""
    nodes_data = []

    def collect_node(node, node_id="0"):
        node_data = {
            "node_id": node_id,
            "action": node.action,
            "raw_action": node.raw_action,
            "state": node.state[:500] if node.state else None,
            "visit_count": node.visit_count,
            "value_sum": node.value_sum,
            "q_value": node.q_value,
            "prior": node.prior,
            "reward": node.reward,
            "is_terminal": node.is_terminal,
            "depth": node.stats.depth if node.stats else 0,
            "entropy": node.action_entropy,
        }
        nodes_data.append(node_data)

        for i, (action, child) in enumerate(node.children.items()):
            child_id = f"{node_id}_{i}"
            collect_node(child, child_id)

    collect_node(root)

    return {
        "task_idx": task_idx,
        "task_id": task_id,
        "root_visits": root.visit_count,
        "tree_size": root.tree_size(),
        "tree_depth": root.tree_depth(),
        "nodes": nodes_data
    }


def main():
    """主函数 - 执行一次MCTS搜索并收集数据"""
    import argparse
    parser = argparse.ArgumentParser(description="MCTS Data Collection Test")
    parser.add_argument("--selection_strategy", default="uct",
                       choices=["uct", "puct", "greedy", "epsilon_greedy"],
                       help="选择策略 (默认: uct)")
    parser.add_argument("--c_puct", type=float, default=1.414)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--task_idx", type=int, default=0)
    parser.add_argument("--n_simulations", type=int, default=20)
    parser.add_argument("--n_actions", type=int, default=3)
    args = parser.parse_args()

    print("="*60)
    print("ExpDistillation - MCTS Data Collection Test")
    print("="*60)

    # 配置
    task_idx = args.task_idx
    n_simulations = args.n_simulations
    n_actions = args.n_actions

    output_dir = Path("./test_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 初始化模型
    print("\n[1/3] 初始化 DeepSeek API 模型...")
    model = APILLMModel(
        model_name_or_path="deepseek/deepseek-v3.2-exp",
        api_type="openai",
        api_key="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",
        api_base="https://openrouter.ai/api/v1",
        timeout=120,
    )

    if not model.initialize():
        print("[-] 模型初始化失败")
        sys.exit(1)
    print("[+] 模型初始化成功")

    # 2. 初始化环境
    print("\n[2/3] 初始化 AlfWorld 环境...")
    env = AlfWorldEnvWrapper(AlfWorldConfig(
        env_server_base="http://127.0.0.1:36003",
        timeout=300,
    ))

    if not env.initialize():
        print("[-] 环境初始化失败，请确保服务器已启动")
        sys.exit(1)
    print("[+] 环境初始化成功")

    # 3. 执行MCTS搜索
    print("\n[3/3] 执行MCTS搜索...")
    print("-"*60)

    # 注意：obs 已包含任务描述和可用动作（由 env.observe() 返回）
    obs = env.reset(str(task_idx))
    task_id = env.mappings[task_idx]['task_type'] + '_trial_' + env.mappings[task_idx]['task_id'] \
              if task_idx < len(env.mappings) else str(task_idx)

    print(f"[*] Initial observation (包含任务描述): {obs[:200]}...")

    # 创建选择策略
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

    print(f"\n[*] Using selection strategy: {selection_strategy.__class__.__name__}")

    # 配置搜索器
    search_config = SearchConfig(
        n_simulations=n_simulations,
        n_actions_per_expansion=n_actions,
        max_depth=30,
        c_puct=args.c_puct,
        use_puct=False,
        temperature=0.7,
        use_value_eval=False,
    )

    searcher = LLMMCTSSearcher(
        env=env,
        llm_model=model,
        config=search_config,
        selection_strategy=selection_strategy,
        verbose=True
    )

    # 执行一次MCTS搜索
    # 注意：obs 已包含任务描述和可用动作（与AgentGym一致）
    start_time = time.time()
    root = searcher.search(initial_obs=obs)
    search_time = time.time() - start_time

    # 收集树数据
    tree_data = collect_mcts_tree_data(root, task_id, task_idx)
    tree_data["search_time"] = search_time
    tree_data["search_config"] = {
        "n_simulations": n_simulations,
        "n_actions_per_expansion": n_actions,
    }

    # 获取top actions
    tree_data["top_actions"] = [
        {"action": act, "visits": visits, "q_value": q, "prior": p}
        for act, visits, q, p in searcher.get_top_actions(5)
    ]

    print("\n" + "="*60)
    print("MCTS搜索完成!")
    print("="*60)
    print(f"树大小: {tree_data['tree_size']}")
    print(f"树深度: {tree_data['tree_depth']}")
    print(f"根节点访问: {tree_data['root_visits']}")
    print(f"搜索时间: {search_time:.2f}s")

    print("\nTop 5 actions:")
    for i, act in enumerate(tree_data["top_actions"], 1):
        print(f"  {i}. {act['action'][:40]:40s} | visits={act['visits']:4d} | Q={act['q_value']:.3f}")

    # 保存结果
    output_file = output_dir / f"task_{task_idx:04d}_mcts.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(tree_data, f, indent=2, ensure_ascii=False)

    print(f"\n[+] 结果已保存到: {output_file}")

    # 清理
    model.close()
    env.close()

    print("\n[+] 测试完成!")


if __name__ == "__main__":
    main()
