"""
测试环境隔离性 - 验证顺序验证多个轨迹时环境是否正确重置
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig

def test_env_isolation():
    """测试环境重置是否正确隔离状态"""
    
    env_config = AlfWorldConfig(env_server_base="http://127.0.0.1:36003", timeout=300)
    env = AlfWorldEnvWrapper(env_config)
    
    if not env.initialize():
        print("[-] 环境初始化失败")
        return False
    
    print("[*] 测试1: 同一环境顺序执行不同动作序列")
    
    # 第一次重置到 game 0
    print("\n[1] 第一次重置到 game 0")
    obs1 = env.reset("0")
    print(f"    初始观察长度: {len(obs1)}")
    
    # 执行动作序列 A
    print("    执行: go to desk 1")
    obs_a1, _, _, _ = env.step("go to desk 1")
    
    print("    执行: take alarmclock 1 from desk 1")
    obs_a2, _, _, _ = env.step("take alarmclock 1 from desk 1")
    
    # 检查物品栏
    has_alarmclock = "alarmclock 1" in obs_a2 and "examine alarmclock 1" in env.get_available_actions(obs_a2)
    print(f"    拾取后物品栏有 alarmclock 1: {has_alarmclock}")
    
    # 第二次重置到同一个 game 0
    print("\n[2] 第二次重置到 game 0（应该回到初始状态）")
    obs2 = env.reset("0")
    print(f"    初始观察长度: {len(obs2)}")
    
    # 检查是否回到初始状态
    is_initial_state = "examine alarmclock 1" not in env.get_available_actions(obs2)
    print(f"    重置后物品栏为空（没有 examine alarmclock 1 动作）: {is_initial_state}")
    
    # 执行不同的动作序列 B
    print("    执行: go to desk 1")
    obs_b1, _, _, _ = env.step("go to desk 1")
    
    print("    执行: examine desk 1")
    obs_b2, _, _, _ = env.step("examine desk 1")
    
    print("\n[3] 第三次重置到 game 0")
    obs3 = env.reset("0")
    
    # 比较初始观察
    obs_match = obs1 == obs3
    print(f"    第一次和第三次初始观察完全一致: {obs_match}")
    
    if not obs_match:
        print(f"    观察长度: {len(obs1)} vs {len(obs3)}")
        # 显示差异
        if len(obs1) != len(obs3):
            print(f"    [!] 警告: 观察长度不同，环境状态可能没有正确重置!")
    
    env.close()
    
    print("\n" + "="*70)
    if is_initial_state and obs_match:
        print("[✓] 环境隔离测试通过")
        return True
    else:
        print("[✗] 环境隔离测试失败 - 环境状态在 reset 后未正确重置")
        return False

def test_env_clone():
    """测试环境克隆功能"""
    
    env_config = AlfWorldConfig(env_server_base="http://127.0.0.1:36003", timeout=300)
    env = AlfWorldEnvWrapper(env_config)
    
    if not env.initialize():
        print("[-] 环境初始化失败")
        return False
    
    print("\n[*] 测试2: 环境克隆功能")
    
    # 重置并执行一些动作
    print("\n[1] 重置环境并执行动作")
    env.reset("0")
    env.step("go to desk 1")
    env.step("take alarmclock 1 from desk 1")
    
    # 获取当前观察
    obs_before = env.observe()
    has_item_before = "examine alarmclock 1" in env.get_available_actions(obs_before)
    print(f"    原环境物品栏有 alarmclock 1: {has_item_before}")
    
    # 克隆环境
    print("\n[2] 克隆环境")
    cloned_env = env.clone()
    
    # 检查克隆后的状态
    obs_cloned = cloned_env.observe()
    has_item_cloned = "examine alarmclock 1" in cloned_env.get_available_actions(obs_cloned)
    print(f"    克隆环境物品栏有 alarmclock 1: {has_item_cloned}")
    
    # 在克隆环境执行动作
    print("\n[3] 在克隆环境执行动作")
    cloned_env.step("go to dresser 1")
    obs_after_clone = cloned_env.observe()
    
    # 原环境应该不受影响
    obs_original = env.observe()
    print(f"    原环境观察长度: {len(obs_original)}")
    print(f"    克隆环境观察长度: {len(obs_after_clone)}")
    
    # 关闭克隆环境
    cloned_env.close()
    env.close()
    
    print("\n" + "="*70)
    if has_item_before == has_item_cloned:
        print("[✓] 环境克隆测试通过")
        return True
    else:
        print("[✗] 环境克隆测试失败 - 克隆状态与原环境不一致")
        return False

if __name__ == "__main__":
    print("="*70)
    print("环境隔离性和克隆功能测试")
    print("="*70)
    
    result1 = test_env_isolation()
    result2 = test_env_clone()
    
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    print(f"环境隔离测试: {'通过' if result1 else '失败'}")
    print(f"环境克隆测试: {'通过' if result2 else '失败'}")
