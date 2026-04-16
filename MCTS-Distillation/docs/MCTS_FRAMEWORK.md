# ExpDistillation 中的 LLM-MCTS 框架解析

本文聚焦 ExpDistillation 目录下的 MCTS 流程，结合核心公式、流程逻辑、图示与代码进行说明。内容以代码为准，覆盖搜索器、节点结构、选择策略、环境接口与模型接口。

## 1. 总体流程与核心差异

ExpDistillation 使用 LLM 驱动的 MCTS 流程：

```
Selection → Expansion → Evaluation → Backup
```

与标准 MCTS 的区别在于：不做随机 rollout，而是用 LLM 或启发式对状态价值进行评估；扩展阶段由 LLM 生成候选动作，环境负责动作解析与执行。流程实现位于 [searcher.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py#L50-L426)。

### 1.1 流程图示

```mermaid
flowchart TD
    A[初始化根节点] --> B[Selection 选择叶子]
    B --> C{是否可扩展?}
    C -- 是 --> D[Expansion LLM生成动作]
    D --> E[env.parse_action + env.step]
    E --> F[Evaluation 价值评估]
    C -- 否 --> F
    F --> G[Backup 回溯更新]
    G --> B
```

流程主循环见 [LLMMCTSSearcher.search](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py#L98-L175)。

## 2. 关键数据结构

### 2.1 节点结构 MCTSNode

节点表示一个环境状态与到达该状态的动作，并保存 LLM 相关的概率、熵和完整对话 messages。核心字段见 [node.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/node.py#L21-L188)。

```python
@dataclass
class MCTSNode:
    state: Optional[str]
    parent: Optional['MCTSNode']
    children: Dict[str, 'MCTSNode']
    action: Optional[str]
    raw_action: Optional[str]
    visit_count: int
    value_sum: float
    prior: float
    action_entropy: float
    action_log_prob: float
    messages: List[Dict[str, str]]
    reward: float
    is_terminal: bool
```

Q 值定义为：

```
Q(s,a) = value_sum / visit_count
```

对应实现为 [MCTSNode.q_value](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/node.py#L75-L85)。

### 2.2 环境与动作解析

环境负责将 LLM 生成文本解析为可执行动作，并执行动作返回新状态与奖励。接口定义在 [base_env.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/env/base_env.py#L24-L165)，AlfWorld 实现在 [alfworld_env.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/env/alfworld_env.py#L1-L346)。

关键步骤：

- `get_conversation_start` 构造初始 messages（系统提示 + 初始观察）
- `parse_action` 从 LLM 输出中提取 Action
- `step` 执行动作并返回新观察、奖励、结束标记

## 3. 选择策略与评分公式

### 3.1 UCT

公式（与代码一致）：

```
UCT(s, a) = Q(s, a) + c * sqrt(2 * ln(N(s)) / N(s, a))
```

实现：
- 评分函数：[MCTSNode.uct_score](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/node.py#L97-L121)
- 选择策略：[UCTSelection](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/strategies.py#L44-L87)

### 3.2 PUCT

公式（与代码一致）：

```
PUCT(s, a) = Q(s, a) + c * P(s, a) * sqrt(N(s)) / (1 + N(s, a))
```

实现：
- 评分函数：[MCTSNode.puct_score](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/node.py#L123-L147)
- 选择策略：[PUCTSelection](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/strategies.py#L90-L136)

## 4. 四阶段流程与代码映射

### 4.1 Selection（选择）

从根节点开始，反复选择评分最高的子节点，直到叶子或终止。实现见 [LLMMCTSSearcher._select](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py#L177-L202)。

```python
while not current.is_leaf and not current.is_terminal and depth < max_depth:
    action, child = selection_strategy.select(current)
    current = child
```

### 4.2 Expansion（扩展）

扩展阶段由 LLM 生成多个候选动作，环境解析动作并执行，从而得到子节点状态。实现见 [LLMMCTSSearcher._expand](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py#L204-L276)。

关键逻辑：

```python
results = llm_model.generate_multiple(messages, n=n_actions, ...)
action = env.parse_action(result.text)
obs, reward, done, _ = cloned_env.step(action)
child = node.add_child(action=action, state=obs, ...)
```

要点：

- `messages` 是完整对话历史，扩展时追加 assistant 回复与新 observation
- 当前实现将 `prior` 设为 1.0（等先验）
- `action_entropy` 近似用 `-log_prob` 表示不确定性

### 4.3 Evaluation（评估）

当前实现使用启发式价值评估，若节点已终止则直接返回奖励。实现见 [LLMMCTSSearcher._evaluate](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py#L278-L301)。

```python
if node.is_terminal:
    return node.reward
if not use_value_eval:
    return _heuristic_evaluate(node)
return _heuristic_evaluate(node)
```

启发式评估基于先验概率：`prior > 0.5` 返 0.5，否则返 0.0。

### 4.4 Backup（回溯）

将评估价值回传至根节点，同时引入折扣因子 `gamma` 与即时奖励。实现见 [LLMMCTSSearcher._backup](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py#L303-L320)。

数学形式：

```
N(s,a) ← N(s,a) + 1
W(s,a) ← W(s,a) + discount * value
value ← reward + gamma * value
discount ← discount * gamma
```

对应代码片段：

```python
current.visit_count += 1
current.value_sum += discount * value
value = current.reward + gamma * value
discount *= gamma
```

## 5. LLM 与环境的分工

### 5.1 LLM 只生成文本

模型接口仅负责生成字符串，不解析动作。接口定义见 [base.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/models/base.py#L1-L131)，实现包括：

- vLLM 本地推理：[vllm_model.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/models/vllm_model.py#L1-L221)
- API 远程推理：[api_model.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/models/api_model.py#L1-L271)

### 5.2 环境解析动作并执行

动作解析由环境完成（如 AlfWorld 的 REACT 格式解析），实现见 [AlfWorldEnvWrapper.parse_action](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/env/alfworld_env.py#L160-L233)。这保证了模型与环境解耦，便于替换环境或动作格式。

## 6. 从入口到搜索结果的执行路径

主入口位于 [run_mcts_llm.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/run_mcts_llm.py#L1-L329)：

1. 初始化模型与环境  
2. 构造 `SearchConfig`  
3. 创建 `LLMMCTSSearcher`  
4. 调用 `search()` 执行完整搜索  
5. 采集搜索树数据用于蒸馏  

这一流程与测试脚本中的简化版是一致的，但真实运行会依赖 AlfWorld 服务器与模型。

## 7. 关键实现特征与设计取舍

- 叶子节点只有在被访问过后才扩展：避免首次访问就扩展导致树形膨胀  
- 扩展时即时执行动作填充状态：减少后续模拟的复杂度  
- 价值评估当前为启发式：便于替换为真正的 LLM 价值头  
- 记录 messages 历史：直接用于蒸馏与复现实验  

## 8. 进一步阅读

- 节点结构与 Q 值计算：[node.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/node.py)  
- 搜索核心流程：[searcher.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/searcher.py)  
- 选择策略实现：[strategies.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/core/strategies.py)  
- 环境封装与动作解析：[alfworld_env.py](file:///data/szs/250010072/gwy/Agent-Distillation/ExpDistillation/mcts_llm/env/alfworld_env.py)  
