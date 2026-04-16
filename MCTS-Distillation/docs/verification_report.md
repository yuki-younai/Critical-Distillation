# MCTS 采样轨迹验证报告

## 执行摘要

使用 `verify_sampled_trajectories.py` 对 MCTS 采样轨迹进行验证，发现**环境状态不一致问题**。

## 验证结果

### 测试文件
- 轨迹文件: `mcts_results/Qwen2.5-3B-Instruct_RandomPUCT_T1.0_20260308_163445/task_traj_000{0-4}.json`
- 环境服务器: `http://127.0.0.1:36003` (AlfWorld)
- 测试轨迹数: 每文件3-5条

### 验证结果统计

| 任务 | 总轨迹 | 完全匹配 | 不匹配 | 步匹配率 |
|-----|-------|---------|-------|---------|
| 0   | 3     | 1 (33%) | 2     | 55.6%   |
| 1   | 5     | 1 (20%) | 4     | 66.7%   |

## 问题分析

### 问题现象
第一条轨迹（成功路径）验证通过，但后续轨迹在特定步骤出现观察不匹配：

**期望观察**（轨迹中保存）:
```
Nothing happens.
AVAILABLE ACTIONS: go to bed 1,go to desk 1,...
```

**实际观察**（重新执行）:
```
Nothing happens.
AVAILABLE ACTIONS: examine alarmclock 1,examine dresser 1,go to bed 1,...
```

关键差异: 实际观察多了 `examine alarmclock 1` 动作，说明 alarmclock 1 **仍在物品栏中**。

### 根本原因

**MCTS 扩展阶段的环境状态管理错误**

在 `mcts_llm/core/searcher.py` 第496行：

```python
def _expand(self, node: MCTSNode, iter_idx: int):
    ...
    # 克隆环境并执行动作，获取真实状态
    cloned_env = self.env.clone()  # ← 问题在这里
    obs, reward, done, info = cloned_env.step(action)
```

**问题**: `self.env.clone()` 克隆的是 `self.env` 的**当前状态**，而不是要扩展的 `node` 对应的**正确状态**。

在 MCTS 迭代过程中：
1. `self.env` 在搜索开始时被初始化到根节点状态
2. 每次扩展时，应该从根节点重放动作到当前节点，或使用正确的环境状态
3. 但当前实现直接克隆 `self.env`，而 `self.env` 的状态在之前的迭代中可能已被改变

这导致：
- 扩展时使用的环境状态可能不正确
- 保存的子节点观察是基于错误的状态
- 验证时重新执行得到正确的观察，与保存的不匹配

### 验证测试

执行了环境隔离性测试：
1. **环境 reset 测试**: ✓ 通过 - 多次 reset 能正确回到初始状态
2. **环境 clone 测试**: ✓ 通过 - 克隆能正确复制状态

测试证明环境本身工作正常，问题出在 MCTS 搜索代码中环境状态的管理。

## 影响评估

### 严重程度: **高**

此问题导致：
1. **MCTS 搜索基于错误状态进行决策** - 扩展节点时使用了不正确的环境状态
2. **生成的轨迹不可靠** - 保存的观察与实际执行不一致
3. **训练数据质量下降** - 如果使用这些轨迹进行训练，模型会学习到错误的状态-动作对应关系
4. **验证失败** - 无法正确验证采样轨迹的正确性

### 受影响的轨迹特征

- 出现在从同一父节点分出的不同分支上
- 共享前缀动作的轨迹后续步骤出现差异
- 通常在物品状态相关的动作上出现不一致

## 建议修复

### 方案1: 在扩展前重放动作序列（推荐）

在 `_expand` 中，从根节点到当前节点重放所有动作：

```python
def _expand(self, node: MCTSNode, iter_idx: int):
    # 重置环境到根节点状态
    temp_env = self.env.clone()
    
    # 从根节点到当前节点重放动作
    path = self._get_path_from_root(node)  # 获取路径
    for action in path:
        temp_env.step(action)
    
    # 现在 temp_env 处于正确状态，继续扩展
    ...
```

### 方案2: 在每个节点保存环境状态

- 每个 MCTSNode 保存对应的环境状态（或环境克隆）
- 扩展时直接从父节点的环境状态克隆
- 内存开销较大，需要定期清理

### 方案3: 使用不可变环境

- 每次环境操作返回新环境实例
- 避免状态共享和修改
- 需要修改环境包装器接口

## 后续行动

1. **立即**: 修复 `searcher.py` 中的环境状态管理
2. **验证**: 重新运行 MCTS 采样，验证轨迹正确性
3. **测试**: 添加单元测试确保环境状态隔离性
4. **文档**: 更新代码注释说明环境管理逻辑

## 附录

### 测试命令

```bash
# 启动环境服务器
cd /data/szs/250010072/gwy/Agent-Distillation/AgentGym-main
uvicorn agentenv_alfworld:app --host 0.0.0.0 --port 36003

# 运行验证
cd /data/szs/250010072/gwy/Agent-Distillation/ExpDistillation
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/Qwen2.5-3B-Instruct_RandomPUCT_T1.0_20260308_163445/task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --verbose \
    --max_trajectories 3
```

### 环境信息

- AlfWorld 版本: 0.4.2
- AgentGym 路径: `/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main`
- 环境克隆方式: pickle + fallback to replay
