# MCTS 环境状态修复验证指南

## 修复内容总结

### 问题
`_expand` 方法中直接克隆 `self.env`，但 `self.env` 的状态并不是当前要扩展节点对应的状态。

### 修复
1. 添加了 `_get_path_from_root(node)` 方法，获取从根节点到当前节点的动作路径
2. 修改了 `_expand` 方法，在克隆环境后：
   - 首先重放 `path_from_root` 中的所有动作
   - 然后执行新生成的动作

### 代码变更

**文件**: `mcts_llm/core/searcher.py`

**添加的方法** (第136-153行):
```python
def _get_path_from_root(self, node: MCTSNode) -> List[str]:
    """
    获取从根节点到当前节点的动作路径

    Returns:
        动作列表，从根节点的第一个动作到当前节点的动作
    """
    path = []
    current = node

    # 从当前节点回溯到根节点，收集动作
    while current.parent is not None:
        # 找到当前节点在父节点children中的action
        for action, child in current.parent.children.items():
            if child is current:
                path.append(action)
                break
        current = current.parent

    # 反转路径，使其从根节点开始
    path.reverse()
    return path
```

**修改的 _expand 方法** (第495-514行):
```python
# 预计算从根节点到当前节点的路径，用于环境状态恢复
path_from_root = self._get_path_from_root(node)

for action, raw_text, log_prob, metadata in actions_data:
    ...
    # 克隆环境并恢复到当前节点的状态
    # 关键修复：必须从根节点重放动作到当前节点，确保状态正确
    cloned_env = self.env.clone()
    try:
        # 重放从根节点到当前节点的所有动作
        for path_action in path_from_root:
            _, _, done_temp, _ = cloned_env.step(path_action)
            if done_temp:
                if self.verbose:
                    print(f"    - Warning: Path action '{path_action}' caused termination during replay")
                break

        # 执行新动作获取真实状态
        obs, reward, done, info = cloned_env.step(action)
        child_messages.append({"role": "user", "content": obs})
    finally:
        cloned_env.close()
```

## 验证修复的方法

### 方法1: 运行单元测试
```bash
cd /data/szs/250010072/gwy/Agent-Distillation/ExpDistillation
python test_fix_simple.py
```

预期输出:
```
[✓] 所有路径测试通过!
[✓] 环境状态一致性测试通过!
[✓] 所有测试通过! 修复已成功应用。
```

### 方法2: 重新运行 MCTS 采样并验证

**步骤1**: 运行修复后的 MCTS 采样
```bash
cd /data/szs/250010072/gwy/Agent-Distillation/ExpDistillation
python run_mcts_llm.py \
    --model_name /path/to/your/model \
    --env_server http://127.0.0.1:36003 \
    --output_dir mcts_results_fixed \
    --num_tasks 3 \
    --n_simulations 20
```

**步骤2**: 验证新生成的轨迹
```bash
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results_fixed/.../task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --verbose \
    --max_trajectories 5
```

### 方法3: 检查代码逻辑

手动检查 `mcts_llm/core/searcher.py`:
1. 确认 `_get_path_from_root` 方法已添加
2. 确认 `_expand` 方法中调用了 `self._get_path_from_root(node)`
3. 确认克隆环境后先重放了路径动作

## 为什么旧轨迹验证仍然失败

已生成的轨迹文件 (`task_traj_*.json`) 是用旧代码生成的，其中包含错误的环境状态。验证程序会比较：
- 轨迹中保存的观察（基于错误状态）
- 重新执行得到的观察（基于正确状态）

因此，旧轨迹验证失败是预期的，这证明了旧代码确实有 bug。

## 修复后的预期行为

使用修复后的代码运行 MCTS:
1. 所有扩展操作都基于正确的环境状态
2. 生成的轨迹观察与重新执行的结果一致
3. 验证通过率应接近 100%

## 回滚方案

如果修复导致问题，可以回滚到原始版本:
```bash
cd /data/szs/250010072/gwy/Agent-Distillation/ExpDistillation
git diff mcts_llm/core/searcher.py > fix.patch
git checkout mcts_llm/core/searcher.py
```
