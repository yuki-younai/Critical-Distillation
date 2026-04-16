#!/usr/bin/env python3
"""
MCTS流程测试脚本 (数据收集版本)
不调用大模型，使用Mock模型测试一次MCTS搜索
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import random
import time
import json

from mcts_llm import (
    BaseLLMModel,
    LLMGenerationResult,
    LLMMCTSSearcher,
    SearchConfig,
    UCTSelection,
    PUCTSelection,
    RandomPUCTSelection,
    GreedySelection,
    EpsilonGreedySelection,
    BaseEnvWrapper,
    EpisodeResult,
    EnvConfig,
    MCTSNode,
)


class MockLLMModel(BaseLLMModel):
    """Mock LLM模型"""

    MOCK_ACTIONS = [
        "go to countertop 1",
        "go to drawer 1",
        "go to fridge 1",
        "take apple from countertop 1",
        "take mug from drawer 1",
        "open fridge 1",
        "close fridge 1",
        "look",
        "inventory",
        "examine countertop 1",
    ]

    def __init__(self, model_name_or_path: str = "mock", n_actions: int = 3, **kwargs):
        super().__init__(model_name_or_path, **kwargs)
        self.n_actions = n_actions
        self.call_count = 0

    def initialize(self) -> bool:
        self._initialized = True
        print(f"[MockLLMModel] Initialized")
        return True

    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMGenerationResult:
        self.call_count += 1
        action = random.choice(self.MOCK_ACTIONS)
        return LLMGenerationResult(
            text=f"Action: {action}",
            log_prob=-1.0 + random.random(),
        )

    def generate_multiple(self, messages: List[Dict[str, str]], n: int = 5, **kwargs) -> List[LLMGenerationResult]:
        self.call_count += 1
        actions = random.sample(self.MOCK_ACTIONS, min(n, len(self.MOCK_ACTIONS)))
        return [
            LLMGenerationResult(
                text=f"Action: {action}",
                log_prob=-2.0 + random.random() * 2
            )
            for action in actions
        ]

    def close(self):
        self._initialized = False
        print(f"[MockLLMModel] Closed (total calls: {self.call_count})")

    def compute_logprob(
        self,
        messages: List[Dict[str, str]],
        response: str,
    ) -> Dict[str, Any]:
        """计算给定response的log probability（Mock实现）"""
        import math
        return {
            "log_prob": -1.0,
            "log_prob_sum": -5.0,
            "entropy": 0.5,
            "n_tokens": 5,
            "length_normalized_prior": 0.3,
        }


class MockEnvWrapper(BaseEnvWrapper):
    """Mock环境包装器"""

    CONVERSATION_START = [
        {"role": "system", "content": "You are in a household environment."},
        {"role": "assistant", "content": "OK."},
    ]

    def __init__(self, config: EnvConfig = None):
        super().__init__(config or EnvConfig(name="mock_env"))
        self.step_count = 0

    def initialize(self) -> bool:
        self._initialized = True
        return True

    def reset(self, task_id: str) -> str:
        self.step_count = 0
        return "You are in a room. You see a countertop and a fridge."

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        self.step_count += 1
        reward = 0.0
        done = self.step_count >= 5  # 5步后终止
        return f"You did: {action}", reward, done, {}

    def parse_action(self, text: str) -> str:
        import re
        match = re.search(r'Action:\s*(.+)', text)
        return match.group(1).strip() if match else text.strip()

    def clone(self) -> 'MockEnvWrapper':
        cloned = MockEnvWrapper(self.config)
        cloned._initialized = self._initialized
        cloned.step_count = self.step_count
        return cloned

    def close(self):
        self._initialized = False


def collect_tree_data(root: MCTSNode) -> Dict:
    """收集树数据"""
    return {
        "tree_size": root.tree_size(),
        "tree_depth": root.tree_depth(),
        "root_visits": root.visit_count,
        "nodes": len(root.get_all_nodes())
    }


def test_mcts_search(selection_strategy=None):
    """测试一次MCTS搜索 - 数据收集模式"""
    print("\n" + "="*60)
    print("Test: MCTS Search (Data Collection Mode)")
    if selection_strategy:
        print(f"Selection Strategy: {selection_strategy.__class__.__name__}")
    print("="*60)

    model = MockLLMModel(n_actions=3)
    env = MockEnvWrapper()
    model.initialize()
    env.initialize()

    # 配置搜索
    search_config = SearchConfig(
        n_simulations=10,
        n_actions_per_expansion=3,
        max_depth=5,
        temperature=0.7,
        use_value_eval=False,
    )

    # 执行一次MCTS搜索
    # 注意：obs 已包含任务描述和可用动作（与AgentGym一致）
    obs = env.reset("0")

    print(f"\n[*] Initial observation: {obs}")
    print(f"[*] Running MCTS search ({search_config.n_simulations} simulations)...")

    searcher = LLMMCTSSearcher(
        env=env,
        llm_model=model,
        config=search_config,
        selection_strategy=selection_strategy,
        verbose=False
    )

    start_time = time.time()
    root = searcher.search(initial_obs=obs)
    search_time = time.time() - start_time

    # 收集树数据
    tree_data = collect_tree_data(root)

    print(f"\n[Search Result]")
    print(f"  Tree size: {tree_data['tree_size']}")
    print(f"  Tree depth: {tree_data['tree_depth']}")
    print(f"  Root visits: {tree_data['root_visits']}")
    print(f"  Search time: {search_time:.3f}s")
    print(f"  LLM calls: {model.call_count}")

    # 验证树结构
    assert root.tree_size() > 1, "Tree should have more than 1 node"
    assert root.visit_count > 0, "Root should have been visited"

    print("\n[✓] Test passed!")

    model.close()
    env.close()
    return True


def test_uct_vs_puct():
    """测试UCT和PUCT策略"""
    print("\n" + "="*60)
    print("Test: UCT vs PUCT Selection")
    print("="*60)

    root = MCTSNode(state="initial")

    child1 = root.add_child(action="action_a", prior=0.6, state="state_a")
    child1.visit_count = 10
    child1.value_sum = 8.0

    child2 = root.add_child(action="action_b", prior=0.3, state="state_b")
    child2.visit_count = 5
    child2.value_sum = 3.0

    child3 = root.add_child(action="action_c", prior=0.1, state="state_c")
    child3.visit_count = 0

    root.visit_count = 15

    print(f"\nUCT Scores:")
    print(f"  action_a: Q={child1.q_value:.2f}, UCT={child1.uct_score(root.visit_count, 1.414):.3f}")
    print(f"  action_b: Q={child2.q_value:.2f}, UCT={child2.uct_score(root.visit_count, 1.414):.3f}")
    print(f"  action_c: Q={child3.q_value:.2f}, UCT={child3.uct_score(root.visit_count, 1.414):.3f}")

    print(f"\nPUCT Scores:")
    print(f"  action_a: Q={child1.q_value:.2f}, P={child1.prior:.2f}, PUCT={child1.puct_score(root.visit_count, 1.0):.3f}")
    print(f"  action_b: Q={child2.q_value:.2f}, P={child2.prior:.2f}, PUCT={child2.puct_score(root.visit_count, 1.0):.3f}")
    print(f"  action_c: Q={child3.q_value:.2f}, P={child3.prior:.2f}, PUCT={child3.puct_score(root.visit_count, 1.0):.3f}")

    return True


def test_tree_serialization():
    """测试树序列化"""
    print("\n" + "="*60)
    print("Test: Tree Serialization")
    print("="*60)

    root = MCTSNode(state="root", messages=[{"role": "system", "content": "test"}])
    root.visit_count = 10
    root.value_sum = 8.0

    child = root.add_child(
        action="go",
        raw_action="Action: go",
        state="child",
        prior=0.7,
        entropy=0.5,
    )
    child.visit_count = 5
    child.value_sum = 4.0

    data = root.to_dict()
    print(f"\nRoot serialized:")
    print(f"  visits: {data['visit_count']}")
    print(f"  q_value: {data['q_value']:.3f}")
    print(f"  children: {data['children_actions']}")

    all_nodes = root.get_all_nodes_dict()
    print(f"\nTotal nodes: {len(all_nodes)}")

    return True


def test_all_strategies():
    """测试所有选择策略"""
    print("\n" + "="*60)
    print("Test: All Selection Strategies")
    print("="*60)

    strategies = [
        ("UCT", UCTSelection(c_puct=1.414)),
        ("PUCT", PUCTSelection(c_puct=1.0)),
        ("RandomPUCT", RandomPUCTSelection(c_puct=1.0, temperature=1.0)),
        ("Greedy", GreedySelection()),
        ("EpsilonGreedy", EpsilonGreedySelection(epsilon=0.1)),
    ]

    results = []
    for name, strategy in strategies:
        try:
            print(f"\n--- Testing {name} ---")
            success = test_mcts_search(selection_strategy=strategy)
            results.append((name, success))
        except Exception as e:
            print(f"[ERROR] Strategy '{name}' failed: {e}")
            results.append((name, False))

    print("\n" + "="*60)
    print("Strategy Test Summary")
    print("="*60)
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")

    return all(s for _, s in results)


def run_all_tests():
    """运行所有测试"""
    print("\n" + "="*60)
    print("MCTS Data Collection Test Suite")
    print("="*60)

    tests = [
        ("UCT vs PUCT", test_uct_vs_puct),
        ("Tree Serialization", test_tree_serialization),
        ("MCTS Search (UCT)", lambda: test_mcts_search(UCTSelection(c_puct=1.414))),
        ("All Strategies", test_all_strategies),
    ]

    results = []
    for name, test_func in tests:
        try:
            print(f"\n\nRunning: {name}")
            success = test_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n[ERROR] Test '{name}' failed: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    print("\n\n" + "="*60)
    print("Test Summary")
    print("="*60)
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")

    passed = sum(1 for _, s in results if s)
    total = len(results)
    print(f"\nTotal: {passed}/{total} tests passed")

    return all(s for _, s in results)


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
