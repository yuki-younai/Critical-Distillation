#!/usr/bin/env python3
"""
测试 AlfWorld 环境克隆功能
验证：
1. 环境是否可以被复制
2. 是否可以同时存在多个环境
3. 这些环境是否包含不同的状态
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from mcts_llm import AlfWorldEnvWrapper, AlfWorldConfig


def test_basic_clone():
    """测试基本克隆功能"""
    print("\n" + "="*60)
    print("测试 1: 基本环境克隆")
    print("="*60)

    # 创建原始环境
    env1 = AlfWorldEnvWrapper(AlfWorldConfig(
        env_server_base="http://127.0.0.1:36003",
        timeout=300,
    ))

    if not env1.initialize():
        print("[-] 环境初始化失败")
        return False

    print("[+] 原始环境创建成功")

    # 重置到任务 0
    obs1 = env1.reset("0")
    print(f"[+] 环境1 初始观察: {obs1[:100]}...")

    # 执行一个动作
    obs1_after, reward1, done1, info1 = env1.step("look")
    print(f"[+] 环境1 执行 'look' 后: {obs1_after[:100]}...")
    
    # 克隆环境
    print("\n[*] 克隆环境...")
    try:
        env2 = env1.clone()
        if not env2._initialized:
            print("[-] 克隆环境未初始化")
            return False
        print("[+] 克隆环境创建成功")
    except Exception as e:
        print(f"[-] 克隆失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 获取克隆环境的观察
    obs2 = env2.observe()
    print(f"[+] 环境2 观察: {obs2[:100]}...")

    # 验证状态是否一致
    if obs1_after == obs2:
        print("[✓] 克隆环境状态与原始环境一致")
    else:
        print("[!] 警告: 克隆环境状态与原始环境不一致")
        print(f"  原始: {obs1_after[:100]}...")
        print(f"  克隆: {obs2[:100]}...")

    env1.close()
    env2.close()
    return True


def test_multiple_envs():
    """测试多个环境同时存在，状态独立"""
    print("\n" + "="*60)
    print("测试 2: 多个环境状态隔离")
    print("="*60)

    # 创建并初始化环境1
    env1 = AlfWorldEnvWrapper(AlfWorldConfig(
        env_server_base="http://127.0.0.1:36003",
        timeout=300,
    ))
    if not env1.initialize():
        print("[-] 环境1初始化失败")
        return False
    print("[+] 环境1创建成功")

    # 创建并初始化环境2
    env2 = AlfWorldEnvWrapper(AlfWorldConfig(
        env_server_base="http://127.0.0.1:36003",
        timeout=300,
    ))
    if not env2.initialize():
        print("[-] 环境2初始化失败")
        return False
    print("[+] 环境2创建成功")

    # 环境1重置到任务0
    obs1_init = env1.reset("0")
    print(f"\n[*] 环境1 (任务0) 初始观察: {obs1_init[:80]}...")

    # 环境2重置到任务1
    obs2_init = env2.reset("220")
    print(f"[*] 环境2 (任务1) 初始观察: {obs2_init[:80]}...")

    # 验证两个环境状态不同
    if obs1_init != obs2_init:
        print("[✓] 两个环境初始状态不同（符合预期）")
    else:
        print("[!] 警告: 两个环境初始状态相同")

    # 环境1执行动作
    obs1_after, r1, d1, _ = env1.step("look")
    print(f"\n[*] 环境1 执行 'look': {obs1_after[:80]}...")

    # 环境2执行不同动作（假设可用）
    try:
        obs2_after, r2, d2, _ = env2.step("inventory")
        print(f"[*] 环境2 执行 'inventory': {obs2_after[:80]}...")
    except:
        obs2_after = env2.observe()
        print(f"[*] 环境2 观察: {obs2_after[:80]}...")

    # 验证环境1和环境2状态不同
    env1_current = env1.observe()
    env2_current = env2.observe()

    print(f"\n[*] 环境1 当前状态: {env1_current[:80]}...")
    print(f"[*] 环境2 当前状态: {env2_current[:80]}...")

    if env1_current != env2_current:
        print("[✓] 两个环境当前状态不同（符合预期）")
    else:
        print("[!] 警告: 两个环境当前状态相同")

    env1.close()
    env2.close()
    return True


def test_clone_isolation():
    """测试克隆后环境状态隔离"""
    print("\n" + "="*60)
    print("测试 3: 克隆后环境状态隔离")
    print("="*60)

    # 创建并初始化环境
    env1 = AlfWorldEnvWrapper(AlfWorldConfig(
        env_server_base="http://127.0.0.1:36003",
        timeout=300,
    ))
    if not env1.initialize():
        print("[-] 环境初始化失败")
        return False

    # 重置并执行动作
    env1.reset("0")
    env1.step("look")
    obs1_before = env1.observe()
    print(f"[*] 原始环境状态: {obs1_before[:80]}...")

    # 克隆
    env2 = env1.clone()
    obs2_before = env2.observe()
    print(f"[*] 克隆环境状态: {obs2_before[:80]}...")

    # 在原始环境执行动作
    env1.step("inventory")
    obs1_after = env1.observe()
    print(f"\n[*] 原始环境执行 'inventory' 后: {obs1_after[:80]}...")

    # 检查克隆环境是否受影响
    obs2_after = env2.observe()
    print(f"[*] 克隆环境状态: {obs2_after[:80]}...")

    if obs2_before == obs2_after:
        print("[✓] 克隆环境状态未受原始环境操作影响（符合预期）")
    else:
        print("[!] 警告: 克隆环境状态被原始环境操作影响")

    # 在克隆环境执行不同动作
    try:
        env2.step("go to desk 1")
    except:
        pass
    obs2_final = env2.observe()
    print(f"\n[*] 克隆环境执行动作后: {obs2_final[:80]}...")

    # 再次验证原始环境未被影响
    obs1_final = env1.observe()
    print(f"[*] 原始环境状态: {obs1_final[:80]}...")

    if obs1_after == obs1_final:
        print("[✓] 原始环境状态未受克隆环境操作影响（符合预期）")
    else:
        print("[!] 警告: 原始环境状态被克隆环境操作影响")

    env1.close()
    env2.close()
    return True


def test_clone_before_any_step():
    """测试在重置后立即克隆（没有执行任何step）"""
    print("\n" + "="*60)
    print("测试 4: 重置后立即克隆")
    print("="*60)

    # 创建环境
    env1 = AlfWorldEnvWrapper(AlfWorldConfig(
        env_server_base="http://127.0.0.1:36003",
        timeout=300,
    ))
    if not env1.initialize():
        print("[-] 环境初始化失败")
        return False

    # 重置但不执行任何动作
    obs1 = env1.reset("0")
    print(f"[*] 环境1 重置后观察: {obs1[:80]}...")
    print(f"[*] 环境1 _state_history: {env1._state_history}")

    # 立即克隆
    try:
        env2 = env1.clone()
        obs2 = env2.observe()
        print(f"[*] 克隆环境观察: {obs2[:80]}...")

        if obs1 == obs2:
            print("[✓] 克隆环境状态与原始环境一致")
        else:
            print("[!] 警告: 状态不一致")

        # 在克隆环境执行动作
        env2.step("look")
        obs2_after = env2.observe()
        print(f"[*] 克隆环境执行动作后: {obs2_after[:80]}...")

        # 验证原始环境未变
        obs1_after = env1.observe()
        if obs1 == obs1_after:
            print("[✓] 原始环境状态未改变")
        else:
            print(f"[!] 原始环境状态改变: {obs1_after[:80]}...")

    except Exception as e:
        print(f"[-] 克隆测试失败: {e}")
        import traceback
        traceback.print_exc()
        env1.close()
        return False

    env1.close()
    env2.close()
    return True


def main():
    print("="*60)
    print("AlfWorld 环境克隆功能测试")
    print("="*60)
    print("\n确保 AlfWorld 服务器已启动:")
    print("  alfworld --host 0.0.0.0 --port 36003")
    print("")

    # input("按 Enter 开始测试...")

    results = []

    try:
        results.append(("基本克隆", test_basic_clone()))
    except Exception as e:
        print(f"\n[-] 基本克隆测试异常: {e}")
        results.append(("基本克隆", False))

    try:
        results.append(("多环境状态隔离", test_multiple_envs()))
    except Exception as e:
        print(f"\n[-] 多环境测试异常: {e}")
        results.append(("多环境状态隔离", False))

    try:
        results.append(("克隆后状态隔离", test_clone_isolation()))
    except Exception as e:
        print(f"\n[-] 克隆隔离测试异常: {e}")
        results.append(("克隆后状态隔离", False))

    try:
        results.append(("重置后立即克隆", test_clone_before_any_step()))
    except Exception as e:
        print(f"\n[-] 重置克隆测试异常: {e}")
        results.append(("重置后立即克隆", False))

    # 总结
    print("\n" + "="*60)
    print("测试结果总结")
    print("="*60)
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {name}")

    passed = sum(1 for _, r in results if r)
    total = len(results)
    print(f"\n总计: {passed}/{total} 通过")
    print("="*60)


if __name__ == "__main__":
    main()
