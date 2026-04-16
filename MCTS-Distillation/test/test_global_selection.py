#!/usr/bin/env python3
"""
测试全局选择机制
验证当局部搜索失败时，能正确回退到全局选择
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import List, Dict, Any, Tuple
from mcts_llm import (
    BaseLLMModel,
    LLMGenerationResult,
    LLMMCTSSearcher,
    SearchConfig,
    RandomPUCTSelection,
    BaseEnvWrapper,
    EnvConfig,
)


class MockLLMModel(BaseLLMModel):
    """Mock LLM模型"""

    MOCK_ACTIONS = [
        "go to countertop 1",
        "go to drawer 1",
        "go to fridge 1",
        "take apple",
        "take mug",
    ]

    def __init__(self, model_name_or_path: str = "mock", n_actions: int = 3, **kwargs):
        super().__init__(model_name_or_path, **kwargs)
        self.n_actions = n_actions
        self.call_count = 0

    def initialize(self) -> bool:
        self._initialized = True
        return True

    def generate(self, messages: List[Dict[str, str]], **kwargs) -> LLMGenerationResult:
        self.call_count += 1
        import random
        action = random.choice(self.MOCK_ACTIONS)
        return LLMGenerationResult(
            text=f"Action: {action}",
            log_prob=-1.0 + random.random(),
        )

    def generate_multiple(self, messages: List[Dict[str, str]], n: int = 5, **kwargs) -> List[LLMGenerationResult]:
        self.call_count += 1
        import random
        actions = random.sample(self.MOCK_ACTIONS, min(n, len(self.MOCK_ACTIONS)))
        return [
            LLMGenerationResult(
                text=f"Action: {action}",
                log_prob=-2.0 + random.random() * 2
            )
            for action in actions
        ]

    def compute_logprob(self, messages: List[Dict[str, str]], response: str) -> Dict[str, Any]:
        return {
            "log_prob": -1.0,
            "log_prob_sum": -5.0,
            "entropy": 0.5,
            "n_tokens": 5,
            "length_normalized_prior": 0.3,
        }

    def close(self):
        self._initialized = False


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
        done = self.step_count >= 5
        return f"You did: {action}", reward, done, {}

    def parse_action(self, text: str) -> str:
        if "Action:" in text:
            return text.split("Action:")[1].strip()
        return text.strip()

    def get_conversation_start(self, initial_obs: str = "") -> List[Dict[str, str]]:
        import copy
        return copy.deepcopy(self.CONVERSATION_START)

    def clone(self):
        return MockEnvWrapper(self.config)

    def close(self):
        self._initialized = False


def test_global_selection():
    """测试全局选择机制"""
    print("\n" + "="*60)
    print("Testing Global Selection Mechanism")
    print("="*60)

    # 创建模型和环境
    model = MockLLMModel(n_actions=2)
    model.initialize()

    env = MockEnvWrapper()
    env.initialize()

    # 配置：小预算迫使全局选择触发
    config = SearchConfig(
        n_simulations=20,
        n_actions_per_expansion=2,  # 小预算
        max_depth=5,
        use_value_eval=False,
    )

    # 使用RandomPUCT策略
    strategy = RandomPUCTSelection(c_puct=1.0, temperature=0.5)

    # 创建搜索器
    searcher = LLMMCTSSearcher(
        env=env,
        llm_model=model,
        config=config,
        selection_strategy=strategy,
        verbose=True
    )

    # 设置全局选择温度
    searcher.set_global_selection_temperature(0.5)

    print(f"\n[*] Configuration:")
    print(f"  - n_simulations: {config.n_simulations}")
    print(f"  - n_actions_per_expansion: {config.n_actions_per_expansion}")
    print(f"  - selection_strategy: RandomPUCT (temp={strategy.temperature})")
    print(f"  - global_selection_temperature: {searcher._global_selection_temperature}")

    # 运行搜索
    obs = env.reset("0")
    root = searcher.search(initial_obs=obs)

    print(f"\n[Results]")
    print(f"  - Tree size: {root.tree_size()}")
    print(f"  - Tree depth: {root.tree_depth()}")
    print(f"  - Root visits: {root.visit_count}")
    print(f"  - LLM calls: {model.call_count}")

    # 验证树已正确构建
    assert root.tree_size() > 1, "Tree should have more than 1 node"
    assert root.visit_count > 0, "Root should have been visited"

    print("\n[✓] Global selection test passed!")

    model.close()
    env.close()
    return True


def test_collect_expandable_nodes():
    """测试收集可扩展节点功能"""
    print("\n" + "="*60)
    print("Testing _collect_expandable_nodes")
    print("="*60)

    from mcts_llm import MCTSNode, NodeStatistics

    # 创建测试树结构
    root = MCTSNode(state='root', stats=NodeStatistics(depth=0))
    root.stats.expansion_count = 0  # 可扩展

    # 子节点1：预算已满
    child1 = root.add_child('action1', state='child1', prior=0.5)
    child1.stats.expansion_count = 5
    child1.stats.depth = 1

    # 子节点2：可扩展
    child2 = root.add_child('action2', state='child2', prior=0.5)
    child2.stats.expansion_count = 0
    child2.stats.depth = 1

    # 孙子节点：可扩展
    grandchild = child1.add_child('action1_1', state='grandchild', prior=0.4)
    grandchild.stats.expansion_count = 0
    grandchild.stats.depth = 2

    # 终止节点：不可扩展
    terminal = child2.add_child('action2_1', state='terminal', prior=0.3)
    terminal.is_terminal = True
    terminal.stats.expansion_count = 0
    terminal.stats.depth = 2

    # 创建搜索器来测试方法
    model = MockLLMModel()
    env = MockEnvWrapper()
    config = SearchConfig(n_actions_per_expansion=3)
    searcher = LLMMCTSSearcher(env, model, config)

    # 测试收集可扩展节点
    expandable = searcher._collect_expandable_nodes(root)

    print(f"\nTree structure:")
    print(f"  - Root (exp_count=0, expandable)")
    print(f"  - Child1 (exp_count=5, full)")
    print(f"    - Grandchild (exp_count=0, expandable)")
    print(f"  - Child2 (exp_count=0, expandable)")
    print(f"    - Terminal (terminal, not expandable)")

    print(f"\nExpandable nodes found: {len(expandable)}")
    for node in expandable:
        print(f"  - {node.state} (depth={node.stats.depth}, exp_count={node.stats.expansion_count})")

    # 验证结果
    assert len(expandable) == 3, f"Should find 3 expandable nodes, found {len(expandable)}"
    states = {n.state for n in expandable}
    assert states == {'root', 'child2', 'grandchild'}, f"Wrong nodes: {states}"

    print("\n[✓] _collect_expandable_nodes test passed!")
    return True


if __name__ == "__main__":
    results = []

    try:
        results.append(("Collect Expandable Nodes", test_collect_expandable_nodes()))
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        results.append(("Collect Expandable Nodes", False))

    try:
        results.append(("Global Selection", test_global_selection()))
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        results.append(("Global Selection", False))

    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")

    if all(s for _, s in results):
        print("\n[✓] All tests passed!")
        sys.exit(0)
    else:
        print("\n[✗] Some tests failed!")
        sys.exit(1)
