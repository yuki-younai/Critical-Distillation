# MCTS采样轨迹环境验证报告

## 验证目的

验证MCTS采样过程中环境克隆的正确性，确保采样的轨迹数据（除黄金轨迹外）与实际环境执行一致。

## 验证方法

1. 从 `task_traj_0000.json` 加载采样的轨迹数据
2. 为每条轨迹**新建环境**（确保环境状态干净）
3. 从messages中提取动作序列
4. 逐轮执行动作，对比实际观察与保存的观察
5. 使用模糊匹配（标准化空白字符）进行比较

## 验证结果

### 总体统计

| 指标 | 数值 | 说明 |
|------|------|------|
| 验证轨迹数 | 76 | task_traj_0000.json中的所有轨迹 |
| 完全匹配 | 1 (1.3%) | 所有步骤观察都一致 |
| 步骤匹配率 | 29.6% (181/612) | 所有步骤的匹配比例 |
| 错误轨迹 | 0 | 无执行错误 |

**结论**: ❌ 环境克隆存在严重问题

### 成功案例分析

唯一匹配的轨迹是黄金轨迹（SFT轨迹）：

- **轨迹ID**: `0_0_0_0_0`
- **深度**: 4步
- **路径**: `go to desk 1 → take alarmclock 1 → go to dresser 1 → use desklamp 1`
- **结果**: 成功完成（reward=1.0）

这条轨迹匹配是因为它直接使用了SFT数据中的动作序列，环境状态与原始数据一致。

### 失败案例分析

**典型差异示例**（轨迹 `0_0_0_0_1_0_0_0` 第3步）：

```
期望观察:
  Nothing happens.
  AVAILABLE ACTIONS: go to bed 1,go to desk 1,go to drawer 1...

实际观察:
  Nothing happens.
  AVAILABLE ACTIONS: examine alarmclock 1,examine dresser 1,go to bed 1...
```

**差异分析**:
- 期望观察中agent**没有**持有alarmclock
- 实际观察中agent**持有**alarmclock（多了`examine alarmclock 1`动作）

这表明环境状态在采样和验证时不一致。

## 问题根因

### 环境克隆机制

`AlfWorldEnvWrapper.clone()` 通过重放历史动作实现状态克隆：

```python
def clone(self) -> 'AlfWorldEnvWrapper':
    cloned = AlfWorldEnvWrapper(self.config)
    if not cloned.initialize():
        raise RuntimeError("Failed to initialize cloned environment")

    # 重放历史状态
    if self._state_history:
        first_state = self._state_history[0]
        cloned.reset(str(first_state[0]))  # 重置到游戏

        # 重放所有动作
        for _, _, action, _, _ in self._state_history:
            if action:
                cloned.step(action)

    return cloned
```

### 问题分析

1. **状态累积错误**: MCTS中每个节点通过clone父节点并执行新动作来扩展，但clone()重放历史时可能无法完全还原复杂状态（如物品持有状态）。

2. **环境实例差异**: 采样时使用的是clone后的环境，而验证时新建环境重放轨迹，两者可能产生不同状态。

3. **动作副作用**: 某些动作可能有随机副作用或依赖于不可见的环境状态，导致重放时结果不同。

## 影响评估

### 严重程度: **高**

### 具体影响

1. **数据质量**: 采样的轨迹数据不可靠，观察记录与实际环境状态不符
2. **训练效果**: 基于错误轨迹的训练数据会导致模型学习到错误的状态-动作映射
3. **评估偏差**: 成功率等指标无法准确反映模型真实性能
4. **可复现性**: 实验结果难以复现

## 修复计划

### 方案1: 使用真实状态克隆（推荐）

**目标**: 修改AlfWorld服务器支持真正的状态克隆

**步骤**:
1. 修改AlfWorld服务器，添加`get_state()`和`set_state()`接口
2. 修改`AlfWorldEnvWrapper.clone()`使用状态序列化而非动作重放
3. 验证状态克隆的正确性

**优点**: 彻底解决状态不一致问题
**缺点**: 需要修改AlfWorld服务器代码

### 方案2: 验证后过滤

**目标**: 采样后验证轨迹，只保留验证通过的轨迹

**步骤**:
1. 运行MCTS采样
2. 使用`verify_sampled_trajectories.py`验证每条轨迹
3. 只保留完全匹配的轨迹用于训练
4. 记录并分析不匹配的原因

**优点**: 不需要修改环境代码
**缺点**: 会丢失大量采样数据，降低采样效率

### 方案3: 单环境实例采样

**目标**: 避免使用clone，在同一环境实例中采样

**步骤**:
1. 修改MCTS扩展逻辑，不使用`env.clone()`
2. 使用单一环境实例，通过save/restore机制管理状态
3. 或使用深度拷贝序列化环境状态

**优点**: 减少状态不一致的可能性
**缺点**: 需要重写MCTS扩展逻辑

### 方案4: 动作级验证

**目标**: 每执行一个动作就验证观察，及时发现状态偏差

**步骤**:
1. 在MCTS扩展时，每执行一个动作就记录观察
2. 与预期的观察对比，如果不匹配则标记该分支为"不可信"
3. 只使用可信分支的数据

**优点**: 可以实时检测问题
**缺点**: 增加采样开销

## 立即行动建议

### 短期（验证数据质量）

1. **运行完整验证**:
   ```bash
   python test/verify_sampled_trajectories.py \
       --traj_file mcts_results/.../task_traj_0000.json \
       --env_server http://127.0.0.1:36003
   ```

2. **统计问题规模**:
   - 验证所有任务的轨迹文件
   - 统计匹配率分布
   - 识别问题模式

3. **过滤训练数据**:
   - 只使用验证通过的轨迹进行训练
   - 或只使用黄金轨迹进行SFT

### 中期（修复方案）

1. 评估方案1的可行性（修改AlfWorld服务器）
2. 如果不可行，实施方案2（验证后过滤）作为临时方案
3. 实施方案4（动作级验证）作为质量保证

### 长期（架构改进）

1. 考虑使用支持真正状态克隆的环境
2. 或在MCTS中引入状态校验机制
3. 建立持续集成测试，确保环境一致性

## 相关文件

- 验证程序: `test/verify_sampled_trajectories.py`
- 环境实现: `mcts_llm/env/alfworld_env.py`
- MCTS搜索器: `mcts_llm/core/searcher.py` (扩展逻辑)

## 附录: 验证命令

```bash
# 验证单个轨迹文件
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/Qwen2.5-3B-Instruct_RandomPUCT_T1.0_20260308_163445/task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --verbose

# 只验证前10条轨迹
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/.../task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --max_trajectories 10

# 严格匹配模式
python test/verify_sampled_trajectories.py \
    --traj_file mcts_results/.../task_traj_0000.json \
    --env_server http://127.0.0.1:36003 \
    --strict
```

---

**报告生成时间**: 2025-03-08
**验证工具版本**: verify_sampled_trajectories.py (初始版本)
