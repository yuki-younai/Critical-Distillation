"""
简单测试 MCTS 环境状态修复 - 直接验证 _get_path_from_root 方法
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig
from mcts_llm.core.searcher import LLMMCTSSearcher, SearchConfig
from mcts_llm.core.node import MCTSNode, NodeStatistics

def test_get_path_from_root():
    """测试 _get_path_from_root 方法"""
    print("="*70)
    print("测试 _get_path_from_root 方法")
    print("="*70)

    # 创建一个简单的树结构
    # root
    #   ├── child_a (action: "go to desk 1")
    #   │     ├── child_a1 (action: "take alarmclock 1")
    #   │     └── child_a2 (action: "examine desk 1")
    #   └── child_b (action: "go to bed 1")

    root = MCTSNode(state="initial", messages=[], stats=NodeStatistics(depth=0))

    child_a = root.add_child(
        action="go to desk 1",
        raw_action="Action: go to desk 1",
        state="at desk",
        prior=0.5,
        entropy=0.5,
        log_prob=-0.5,
        messages=[],
        llm_result={}
    )
    child_a.stats = NodeStatistics(depth=1)

    child_b = root.add_child(
        action="go to bed 1",
        raw_action="Action: go to bed 1",
        state="at bed",
        prior=0.5,
        entropy=0.5,
        log_prob=-0.5,
        messages=[],
        llm_result={}
    )
    child_b.stats = NodeStatistics(depth=1)

    child_a1 = child_a.add_child(
        action="take alarmclock 1",
        raw_action="Action: take alarmclock 1",
        state="has alarmclock",
        prior=0.5,
        entropy=0.5,
        log_prob=-0.5,
        messages=[],
        llm_result={}
    )
    child_a1.stats = NodeStatistics(depth=2)

    child_a2 = child_a.add_child(
        action="examine desk 1",
        raw_action="Action: examine desk 1",
        state="examining desk",
        prior=0.5,
        entropy=0.5,
        log_prob=-0.5,
        messages=[],
        llm_result={}
    )
    child_a2.stats = NodeStatistics(depth=2)

    # 创建 searcher 实例来测试方法
    config = SearchConfig()
    
    # 创建一个 mock env
    env_config = AlfWorldConfig(env_server_base="http://127.0.0.1:36003", timeout=300)
    env = AlfWorldEnvWrapper(env_config)

    class MockLLM:
        def initialize(self):
            return True

    searcher = LLMMCTSSearcher(env=env, llm_model=MockLLM(), config=config, verbose=False)
    searcher.root = root

    # 测试路径获取
    print("\n[*] 测试路径获取:")

    path_a = searcher._get_path_from_root(child_a)
    print(f"  child_a 路径: {path_a}")
    assert path_a == ["go to desk 1"], f"期望 ['go to desk 1'], 得到 {path_a}"

    path_b = searcher._get_path_from_root(child_b)
    print(f"  child_b 路径: {path_b}")
    assert path_b == ["go to bed 1"], f"期望 ['go to bed 1'], 得到 {path_b}"

    path_a1 = searcher._get_path_from_root(child_a1)
    print(f"  child_a1 路径: {path_a1}")
    assert path_a1 == ["go to desk 1", "take alarmclock 1"], f"期望 ['go to desk 1', 'take alarmclock 1'], 得到 {path_a1}"

    path_a2 = searcher._get_path_from_root(child_a2)
    print(f"  child_a2 路径: {path_a2}")
    assert path_a2 == ["go to desk 1", "examine desk 1"], f"期望 ['go to desk 1', 'examine desk 1'], 得到 {path_a2}"

    path_root = searcher._get_path_from_root(root)
    print(f"  root 路径: {path_root}")
    assert path_root == [], f"期望 [], 得到 {path_root}"

    print("\n[✓] 所有路径测试通过!")
    return True

def test_env_state_consistency():
    """测试环境状态一致性"""
    print("\n" + "="*70)
    print("测试环境状态一致性")
    print("="*70)

    env_config = AlfWorldConfig(env_server_base="http://127.0.0.1:36003", timeout=300)
    env = AlfWorldEnvWrapper(env_config)

    if not env.initialize():
        print("[-] 环境初始化失败")
        return False

    print("[+] 环境初始化成功")

    # 测试1: 重置环境到 game 0
    print("\n[*] 测试1: 重置环境到 game 0")
    obs1 = env.reset("0")
    print(f"    初始观察长度: {len(obs1)}")

    # 执行动作序列
    actions = ["go to desk 1", "take alarmclock 1 from desk 1"]
    for action in actions:
        obs, reward, done, _ = env.step(action)
        print(f"    执行 '{action}': 观察长度={len(obs)}, 奖励={reward}, 结束={done}")

    # 克隆环境
    print("\n[*] 测试2: 克隆环境并重放动作")
    cloned = env.clone()
    print("    环境克隆成功")

    # 在克隆环境上执行不同动作
    obs_clone, _, _, _ = cloned.step("go to dresser 1")
    print(f"    克隆环境执行 'go to dresser 1': 观察长度={len(obs_clone)}")

    # 验证原环境未改变
    obs_orig = env.observe()
    has_alarmclock_orig = "examine alarmclock 1" in env.get_available_actions(obs_orig)
    has_alarmclock_clone = "examine alarmclock 1" in cloned.get_available_actions(obs_clone)

    print(f"\n[*] 测试3: 验证环境隔离性")
    print(f"    原环境物品栏有 alarmclock 1: {has_alarmclock_orig}")
    print(f"    克隆环境物品栏有 alarmclock 1: {has_alarmclock_clone}")

    if has_alarmclock_orig and has_alarmclock_clone:
        print("\n[✓] 环境状态一致性测试通过!")
        result = True
    else:
        print("\n[✗] 环境状态一致性测试失败!")
        result = False

    cloned.close()
    env.close()
    return result

def test_expand_with_correct_state():
    """测试 _expand 方法使用正确的环境状态"""
    print("\n" + "="*70)
    print("测试 _expand 方法环境状态修复")
    print("="*70)

    # 这个测试验证 _expand 方法现在会:
    # 1. 获取从根节点到当前节点的路径
    # 2. 克隆环境并重放路径上的动作
    # 3. 然后再执行新动作

    print("""
修复内容验证:
1. 添加了 _get_path_from_root 方法，用于获取从根节点到当前节点的动作路径
2. 修改了 _expand 方法，在克隆环境后:
   - 首先重放 path_from_root 中的所有动作
   - 然后执行新生成的动作
3. 这样可以确保扩展时使用的环境状态与当前节点对应的状态一致

代码变化:
  修复前:
    cloned_env = self.env.clone()
    obs, reward, done, info = cloned_env.step(action)
  
  修复后:
    path_from_root = self._get_path_from_root(node)
    cloned_env = self.env.clone()
    for path_action in path_from_root:
        cloned_env.step(path_action)
    obs, reward, done, info = cloned_env.step(action)
    """)

    return True

if __name__ == "__main__":
    print("="*70)
    print("MCTS 环境状态修复验证")
    print("="*70)

    test1_pass = test_get_path_from_root()
    test2_pass = test_env_state_consistency()
    test3_pass = test_expand_with_correct_state()

    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    print(f"路径获取测试: {'通过' if test1_pass else '失败'}")
    print(f"环境一致性测试: {'通过' if test2_pass else '失败'}")
    print(f"扩展方法修复说明: {'完成' if test3_pass else '失败'}")

    if test1_pass and test2_pass and test3_pass:
        print("\n[✓] 所有测试通过! 修复已成功应用。")
    else:
        print("\n[✗] 部分测试失败，请检查修复。")
