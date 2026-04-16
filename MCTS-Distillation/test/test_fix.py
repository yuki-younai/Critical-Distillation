"""
测试 MCTS 环境状态修复
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig
from mcts_llm.core.searcher import LLMMCTSSearcher, SearchConfig
from mcts_llm.models.base import BaseLLMModel, LLMGenerationResult
from typing import List, Dict
import random

class MockLLMModel(BaseLLMModel):
    """模拟 LLM 模型用于测试"""

    def __init__(self):
        super().__init__()
        self.call_count = 0
        # 预定义一些动作序列来模拟不同的分支
        self.action_sequences = {
            0: ["go to desk 1", "take alarmclock 1 from desk 1", "go to dresser 1", "use desklamp 1"],  # 成功路径
            1: ["go to desk 1", "take alarmclock 1 from desk 1", "go to dresser 1", "go to shelf 1"],  # 分支路径
            2: ["go to bed 1", "look", "inventory"],  # 另一条分支
        }

    def initialize(self) -> bool:
        """初始化模型"""
        return True
        
    def generate(self, messages: List[Dict[str, str]], temperature: float = 0.7, 
                 top_p: float = 0.9, max_tokens: int = 500) -> LLMGenerationResult:
        """生成单个回复"""
        self.call_count += 1
        seq_idx = self.call_count % 3
        action_idx = min(self.call_count // 3, 3)
        
        if seq_idx in self.action_sequences and action_idx < len(self.action_sequences[seq_idx]):
            action = self.action_sequences[seq_idx][action_idx]
        else:
            action = random.choice(["look", "inventory", "go to bed 1"])
        
        return LLMGenerationResult(
            text=f"Thought: I should {action}.\nAction: {action}",
            log_prob=-0.5,
            metadata={"entropy": 0.5}
        )
    
    def generate_multiple(self, messages: List[Dict[str, str]], n: int, 
                         temperature: float = 0.7, top_p: float = 0.9, 
                         max_tokens: int = 500) -> List[LLMGenerationResult]:
        """生成多个回复"""
        return [self.generate(messages, temperature, top_p, max_tokens) for _ in range(n)]
    
    def compute_logprob(self, messages: List[Dict[str, str]], response: str) -> Dict[str, float]:
        """计算 log probability"""
        return {"log_prob": -0.5, "entropy": 0.5, "length_normalized_prior": 0.6}

def test_mcts_expansion_state():
    """测试 MCTS 扩展时环境状态是否正确"""
    
    print("="*70)
    print("测试 MCTS 环境状态修复")
    print("="*70)
    
    # 初始化环境
    env_config = AlfWorldConfig(env_server_base="http://127.0.0.1:36003", timeout=300)
    env = AlfWorldEnvWrapper(env_config)
    
    if not env.initialize():
        print("[-] 环境初始化失败")
        return False
    
    print("[+] 环境初始化成功")
    
    # 初始化 Mock LLM
    llm_model = MockLLMModel()
    
    # 配置 MCTS
    config = SearchConfig(
        n_simulations=10,
        max_depth=10,
        n_actions_per_expansion=2,
        temperature=0.7,
        verbose=False
    )
    
    # 创建 searcher
    searcher = LLMMCTSSearcher(
        env=env,
        llm_model=llm_model,
        config=config,
        verbose=True
    )
    
    # 重置环境到 game 0
    print("\n[*] 重置环境到 game 0")
    initial_obs = env.reset("0")
    print(f"[+] 初始观察长度: {len(initial_obs)}")
    
    # 执行 MCTS 搜索
    print("\n[*] 执行 MCTS 搜索...")
    root = searcher.search(initial_obs)
    
    print(f"\n[+] 搜索完成!")
    print(f"    树大小: {root.tree_size()} 节点")
    print(f"    树深度: {root.tree_depth()}")
    
    # 验证：检查每个节点的状态是否与其路径一致
    print("\n[*] 验证节点状态一致性...")
    
    def verify_node(node, env_wrapper, path_actions):
        """验证节点的状态是否与路径动作一致"""
        # 克隆环境并重放路径
        test_env = env_wrapper.clone()
        
        # 重置到正确的游戏
        test_env.reset("0")
        
        # 重放路径上的动作
        for action in path_actions:
            obs, reward, done, _ = test_env.step(action)
            if done:
                break
        
        # 获取当前观察
        current_obs = test_env.observe()
        test_env.close()
        
        # 比较节点的状态与实际执行的状态
        if node.state and current_obs:
            # 使用简化比较（只比较长度和关键内容）
            length_match = abs(len(node.state) - len(current_obs)) < 50
            
            # 检查关键动作是否在可用动作中
            node_actions = set(env_wrapper.get_available_actions(node.state))
            actual_actions = set(env_wrapper.get_available_actions(current_obs))
            
            # 如果长度相近且有重叠的可用动作，认为状态正确
            action_overlap = len(node_actions & actual_actions) > 0
            
            if not length_match or not action_overlap:
                print(f"    [!] 节点状态可能不一致:")
                print(f"        节点状态长度: {len(node.state)}, 实际状态长度: {len(current_obs)}")
                print(f"        路径动作: {path_actions}")
                return False
        
        return True
    
    # 遍历树并验证每个节点
    verified_count = 0
    error_count = 0
    
    def traverse_and_verify(node, path):
        nonlocal verified_count, error_count
        
        if node != root:  # 跳过根节点
            if verify_node(node, env, path):
                verified_count += 1
            else:
                error_count += 1
        
        # 递归验证子节点
        for action, child in node.children.items():
            traverse_and_verify(child, path + [action])
    
    traverse_and_verify(root, [])
    
    print(f"\n[+] 验证完成:")
    print(f"    验证通过: {verified_count} 节点")
    print(f"    验证失败: {error_count} 节点")
    
    env.close()
    
    if error_count == 0:
        print("\n" + "="*70)
        print("[✓] 所有节点状态验证通过!")
        print("="*70)
        return True
    else:
        print("\n" + "="*70)
        print("[✗] 部分节点状态验证失败!")
        print("="*70)
        return False

if __name__ == "__main__":
    # 首先运行一个简单的环境测试
    print("[*] 首先测试环境基本功能...")
    env_config = AlfWorldConfig(env_server_base="http://127.0.0.1:36003", timeout=300)
    env = AlfWorldEnvWrapper(env_config)
    
    if not env.initialize():
        print("[-] 环境初始化失败，请确保环境服务器在运行")
        print("    运行: cd /data/szs/250010072/gwy/Agent-Distillation/AgentGym-main && uvicorn agentenv_alfworld:app --host 0.0.0.0 --port 36003")
        sys.exit(1)
    
    # 测试基本功能
    obs = env.reset("0")
    print(f"[+] 环境重置成功，观察长度: {len(obs)}")
    
    # 执行一些动作
    obs1, r1, d1, _ = env.step("go to desk 1")
    print(f"[+] 动作1执行成功，观察长度: {len(obs1)}, 奖励: {r1}, 结束: {d1}")
    
    obs2, r2, d2, _ = env.step("take alarmclock 1 from desk 1")
    print(f"[+] 动作2执行成功，观察长度: {len(obs2)}, 奖励: {r2}, 结束: {d2}")
    
    # 测试克隆功能
    cloned = env.clone()
    print(f"[+] 环境克隆成功")
    
    # 在克隆环境执行不同动作
    obs3, r3, d3, _ = cloned.step("go to dresser 1")
    print(f"[+] 克隆环境动作执行成功，观察长度: {len(obs3)}")
    
    # 原环境应该不受影响
    obs_orig = env.observe()
    has_alarmclock_orig = "examine alarmclock 1" in env.get_available_actions(obs_orig)
    has_alarmclock_clone = "examine alarmclock 1" in cloned.get_available_actions(obs3)
    
    print(f"[+] 原环境物品栏有 alarmclock 1: {has_alarmclock_orig}")
    print(f"[+] 克隆环境物品栏有 alarmclock 1: {has_alarmclock_clone}")
    
    cloned.close()
    env.close()
    
    print("\n" + "="*70)
    print("环境基本功能正常，开始 MCTS 测试...")
    print("="*70 + "\n")
    
    # 运行 MCTS 测试
    success = test_mcts_expansion_state()
    
    sys.exit(0 if success else 1)
