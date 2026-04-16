"""
LLM-based MCTS搜索器
适用于大语言模型的MCTS流程：Selection -> Expansion -> Backup
模型只生成字符串，动作解析由环境负责
"""

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional, List, TYPE_CHECKING

from .node import MCTSNode, NodeStatistics
from .strategies import SelectionStrategy, UCTSelection

if TYPE_CHECKING:
    from ..models.base import BaseLLMModel
    from ..env.base_env import BaseEnvWrapper


@dataclass
class SearchConfig:
    """
    MCTS搜索配置 - 统一公式版本

    核心参数（4个）:
    - n_simulations: 模拟次数（迭代次数）
    - max_depth: 最大搜索深度
    - c_puct: UCT探索系数（控制探索vs利用）
    - temperature: LLM采样温度（用于生成动作）

    扩展预算参数:
    - sft_branch_budget: SFT轨迹节点总分支预算（基于熵归一化分配）
    - base_expansion_budget: 非SFT节点的基础扩展预算

    统一公式设计：
    - 用"黄金轨迹价值回传"替代复杂参数
    - 深层SFT节点通过价值回传自然获得更高Q值
    - SFT节点和非SFT节点分别分配扩展预算
    """
    n_simulations: int = 50              # 模拟次数（迭代次数）
    max_depth: int = 30                  # 最大搜索深度
    c_puct: float = 1.414                # UCT探索系数（控制探索vs利用）
    temperature: float = 0.7             # LLM采样温度（用于生成动作）

    # 扩展预算参数
    sft_branch_budget: float = 20.0      # SFT轨迹节点总分支预算（基于熵归一化分配）
    base_expansion_budget: int = 5       # 非SFT节点的基础扩展预算

    # SFT距离惩罚：节点距最近SFT祖先越远，被选中概率越低
    # 得分乘以 exp(-sft_distance_penalty * dist)，0表示不启用
    sft_distance_penalty: float = 0.5

    # 以下参数保留向后兼容，但不再作为可调参数使用
    _gamma: float = field(default=0.99, repr=False)              # 标准折扣因子
    _golden_gamma: float = field(default=0.95, repr=False)       # 黄金轨迹价值回传衰减

    def __post_init__(self):
        """配置验证"""
        if self.n_simulations < 1:
            raise ValueError("n_simulations must be >= 1")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if self.c_puct <= 0:
            raise ValueError("c_puct must be > 0")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.sft_branch_budget < 0:
            raise ValueError("sft_branch_budget must be >= 0")
        if self.base_expansion_budget < 1:
            raise ValueError("base_expansion_budget must be >= 1")


@dataclass
class SearchStats:
    """搜索统计信息"""
    n_simulations: int = 0
    total_time: float = 0.0
    avg_iteration_time: float = 0.0
    tree_size: int = 0
    tree_depth: int = 0
    root_visit_count: int = 0
    best_action_visits: int = 0
    expansion_entropy_sum: float = 0.0
    iteration_stats: List[Dict] = field(default_factory=list)


class LLMMCTSSearcher:
    """
    基于LLM的MCTS搜索器

    标准MCTS流程：Selection -> Expansion -> Simulation -> Backup
    LLM-based MCTS流程：Selection -> Expansion -> Evaluation -> Backup

    关键区别：
    - 不使用随机模拟，而是使用LLM评估状态价值
    - 扩展时使用LLM生成多个候选动作
    - 动作解析由环境负责（env.parse_action）
    - 每个节点保存messages格式的对话历史
    """

    def __init__(
        self,
        env: 'BaseEnvWrapper',
        llm_model: 'BaseLLMModel',
        config: SearchConfig = None,
        selection_strategy: SelectionStrategy = None,
        verbose: bool = False,
    ):
        """
        Args:
            env: 环境包装器（负责动作解析）
            llm_model: LLM模型（只负责生成字符串）
            config: 搜索配置
            selection_strategy: 选择策略（默认UCT）
            verbose: 是否打印详细信息
        """
        self.env = env
        self.llm_model = llm_model
        self.config = config or SearchConfig()
        self.verbose = verbose

        # 设置选择策略（统一使用UCT）
        if selection_strategy is None:
            from .strategies import UCTSelection
            self.selection_strategy = UCTSelection(c_puct=self.config.c_puct)
        else:
            self.selection_strategy = selection_strategy

        self.root: Optional[MCTSNode] = None
        self.stats: SearchStats = SearchStats()
        self.golden_path_nodes: List[MCTSNode] = []  # 黄金轨迹节点列表（SFT轨迹）
        self._expandable_nodes_cache: List[MCTSNode] = []  # 可扩展节点缓存
        self._selected_nodes_per_iteration: List[Tuple[int, MCTSNode, str]] = []  # 记录每个迭代选择的节点 (iter, node, selection_type)

    def _get_max_golden_depth(self) -> int:
        """获取黄金轨迹的最大深度"""
        if not self.golden_path_nodes:
            return 0
        return max(node.stats.depth for node in self.golden_path_nodes if node.stats)

    def get_selected_nodes_per_iteration(self) -> List[Tuple[int, str, str]]:
        """
        获取每个迭代选择的节点信息

        Returns:
            列表，每个元素为 (iteration, node_id, selection_type)
            selection_type: "local" 或 "global"
        """
        return [(iter_idx, self._get_node_id(node), sel_type)
                for iter_idx, node, sel_type in self._selected_nodes_per_iteration]

    def _get_node_id(self, node: MCTSNode) -> str:
        """根据节点对象获取节点ID"""
        if node is self.root:
            return "0"
        # 通过遍历树来找到节点ID
        def find_node_id(current: MCTSNode, target: MCTSNode, current_id: str) -> Optional[str]:
            if current is target:
                return current_id
            for i, (action, child) in enumerate(current.children.items()):
                child_id = f"{current_id}_{i}"
                result = find_node_id(child, target, child_id)
                if result:
                    return result
            return None
        return find_node_id(self.root, node, "0") or "unknown"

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

    def search(
        self,
        initial_obs: str,
        env_state: Any = None,
        sft_trajectory: Optional[List[Tuple[str, str]]] = None,
        initial_messages: Optional[List[Dict[str, str]]] = None,
    ) -> MCTSNode:
        """
        执行MCTS搜索

        Args:
            initial_obs: 初始观察（包含任务描述和可用动作）
            env_state: 环境状态（用于clone）
            sft_trajectory: SFT轨迹（可选，用于from_sft模式）
            initial_messages: 初始对话历史（可选，如果提供则使用此代替环境的默认初始messages）

        Returns:
            root_node: 搜索树的根节点
        """
        start_time = time.time()
        self.stats = SearchStats()

        # 1. 初始化根节点
        # 如果提供了 initial_messages，使用它（来自SFT数据集）
        # 否则使用环境提供的标准消息结构
        if initial_messages is None:
            initial_messages = self.env.get_conversation_start(initial_obs)

        self.root = MCTSNode(
            state=initial_obs,
            messages=initial_messages,
            stats=NodeStatistics(depth=0)
        )
        self.root.stats.created_at = 0

        # 2. 如果使用SFT轨迹，先构建初始树
        # 统一公式：黄金轨迹价值回传在_build_tree_from_sft中执行
        if sft_trajectory:
            self._build_tree_from_sft(sft_trajectory, initial_messages)

        # 3. 执行n_simulations次迭代
        self._selected_nodes_per_iteration = []  # 清空之前的记录
        for i in range(self.config.n_simulations):
            iter_start = time.time()

            # Selection: 选择叶子节点（使用局部搜索+全局选择）
            leaf, selection_type = self._select(self.root)

            # 记录选择的节点
            if leaf is not None:
                self._selected_nodes_per_iteration.append((i + 1, leaf, selection_type))

            # 如果没有可扩展节点，跳过本次迭代
            if leaf is None:
                if self.verbose:
                    print(f"\n  [Iter {i+1}] No expandable nodes found, skipping...")
                continue

            if self.verbose and i < 5:  # 只打印前5次迭代的详细信息
                print(f"\n  [Iter {i+1}] Selected leaf:")
                print(f"    - is_leaf: {leaf.is_leaf}")
                print(f"    - is_terminal: {leaf.is_terminal}")
                print(f"    - is_golden_path: {leaf.is_golden_path}")
                print(f"    - visit_count: {leaf.visit_count}")
                print(f"    - children: {len(leaf.children)}")
                print(f"    - expansion_count: {leaf.stats.expansion_count if leaf.stats else 0}")
                print(f"    - depth: {leaf.stats.depth if leaf.stats else 0}")

            # Expansion: 使用LLM扩展节点（仅在非终止且预算未满时）
            # 统一公式：扩展预算使用熵自适应分配（在_collect_expandable_nodes中计算平均熵）
            budget_reached = leaf.expansion_budget_reached(
                self.config.base_expansion_budget,
                avg_entropy=0.0,  # 将在_collect_expandable_nodes中更新
                c_puct=self.config.c_puct
            )
            if not leaf.is_terminal and not budget_reached:
                # 非终止且预算未满的节点才扩展
                if self.verbose and i < 5:
                    print(f"    - Attempting expansion...")
                self._expand(leaf, i + 1)
                # 扩展后选择第一个子节点进行评估
                if leaf.children:
                    eval_node = list(leaf.children.values())[0]
                else:
                    eval_node = leaf
            else:
                if self.verbose and i < 5:
                    if leaf.is_terminal:
                        print(f"    - Skipped expansion (terminal node)")
                    elif budget_reached:
                        print(f"    - Skipped expansion (budget reached: {leaf.stats.expansion_count})")
                eval_node = leaf

            # Evaluation: 评估节点价值（不使用随机模拟）
            value = self._evaluate(eval_node)

            # Backup: 回溯更新
            self._backup(eval_node, value)

            # 记录迭代统计
            iter_time = time.time() - iter_start
            if self.verbose and (i + 1) % max(1, self.config.n_simulations // 10) == 0:
                print(f"  MCTS Iter {i+1}/{self.config.n_simulations}, "
                      f"time={iter_time:.3f}s, tree_size={self.root.tree_size()}")

        # 4. 计算搜索统计
        self.stats.n_simulations = self.config.n_simulations
        self.stats.total_time = time.time() - start_time
        self.stats.avg_iteration_time = self.stats.total_time / self.config.n_simulations if self.config.n_simulations > 0 else 0
        self.stats.tree_size = self.root.tree_size()
        self.stats.tree_depth = self.root.tree_depth()
        self.stats.root_visit_count = self.root.visit_count

        if self.verbose:
            self._print_search_summary()

        return self.root

    def _collect_expandable_nodes(self, node: MCTSNode) -> Tuple[List[MCTSNode], float]:
        """
        收集以node为根的子树中所有可扩展的节点 - 统一公式版本

        可扩展节点定义：
        - 非终止节点
        - 扩展预算未满（使用熵自适应分配）

        统一公式改进：
        - 移除硬编码的离群节点剪枝阈值
        - 计算所有可扩展节点的平均熵（用于扩展预算分配）

        Args:
            node: 起始节点

        Returns:
            (可扩展节点列表, 平均熵)
        """
        expandable = []
        entropies = []

        def dfs(n: MCTSNode):
            if n is None:
                return

            # 检查是否可扩展（使用基础预算检查，稍后根据平均熵重新计算）
            if not n.is_terminal:
                expandable.append(n)
                if n.action_entropy > 0:
                    entropies.append(n.action_entropy)

            # 递归遍历子节点（统一公式：移除硬编码的离群剪枝）
            for child in n.children.values():
                dfs(child)

        dfs(node)

        # 计算平均熵（用于扩展预算分配）
        avg_entropy = sum(entropies) / len(entropies) if entropies else 0.0

        # 根据实际熵预算过滤已用完预算的节点
        filtered_expandable = []
        for n in expandable:
            if not n.expansion_budget_reached(
                self.config.base_expansion_budget,
                avg_entropy=avg_entropy,
                c_puct=self.config.c_puct
            ):
                filtered_expandable.append(n)

        return filtered_expandable, avg_entropy

    def _global_select(self, expandable_nodes: List[MCTSNode]) -> Optional[MCTSNode]:
        """
        全局选择：从所有可扩展节点中按UCT得分概率选择 - 统一公式版本

        统一公式：
        Score(node) = Q(node) + c_puct * B(node) * sqrt(ln(N_parent) / N_node)

        其中B(node)是黄金轨迹基础加成，已包含在uct_score计算中。

        使用softmax将得分转换为概率分布，然后按概率随机采样。
        这允许探索不同的分支，而不是总是选择局部最优路径。

        Args:
            expandable_nodes: 可扩展节点列表

        Returns:
            选中的节点，如果没有可扩展节点则返回None
        """
        if not expandable_nodes:
            return None

        if len(expandable_nodes) == 1:
            return expandable_nodes[0]

        # 计算每个节点的得分（使用父节点的访问次数）
        scores = []
        for node in expandable_nodes:
            parent_visits = node.parent.visit_count if node.parent else 1
            score = self.selection_strategy.get_score(node, parent_visits)

            # SFT距离惩罚：沿父链向上找最近的SFT节点，距离越远惩罚越大
            if self.config.sft_distance_penalty > 0:
                dist = 0
                cur = node
                while cur is not None and not cur.is_golden_path:
                    dist += 1
                    cur = cur.parent
                if cur is None:
                    # 没有SFT祖先，距离设为当前深度（最大惩罚）
                    dist = node.stats.depth if node.stats else dist
                score *= math.exp(-self.config.sft_distance_penalty * dist)

            scores.append(score)

        # 处理无穷大分数（未访问节点）
        max_finite = max((s for s in scores if s != float('inf')), default=100.0)
        adjusted_scores = []
        for s in scores:
            if s == float('inf'):
                adjusted_scores.append(max_finite + 100.0)
            else:
                adjusted_scores.append(s)

        # softmax转换为概率（使用temperature参数）
        max_score = max(adjusted_scores)
        exp_scores = [math.exp((s - max_score) / self.config.temperature) for s in adjusted_scores]
        sum_exp = sum(exp_scores)
        probabilities = [e / sum_exp for e in exp_scores]

        # 按概率随机选择
        import random
        selected_idx = random.choices(range(len(expandable_nodes)), weights=probabilities, k=1)[0]

        if self.verbose:
            selected = expandable_nodes[selected_idx]
            print(f"  [Global Selection] Selected node at depth {selected.stats.depth}, "
                  f"score={scores[selected_idx]:.3f}, prob={probabilities[selected_idx]:.3f}, "
                  f"is_golden={selected.is_golden_path}")

        return expandable_nodes[selected_idx]

    def _select(self, node: MCTSNode) -> Tuple[Optional[MCTSNode], str]:
        """
        Selection阶段：从根到叶子 - 统一公式版本

        首先尝试局部选择（沿着路径向下），如果找不到可扩展节点，
        则回退到全局选择（从整棵树中按概率选择可扩展节点）。

        统一公式改进：
        - 使用熵自适应扩展预算（替代深度衰减的硬编码阈值）
        - 移除max_golden_depth依赖

        Returns:
            (选中的节点, 选择类型)
            选择类型: "local" 表示局部选择, "global" 表示全局选择
            返回 (None, "") 表示整棵树没有可扩展节点（搜索完成）
        """
        current = node
        depth = 0

        # 阶段1: 局部选择 - 沿着路径向下遍历
        # 简化：检查是否可扩展（先假设平均熵为0，即使用基础预算）
        while not current.is_terminal and depth < self.config.max_depth:
            budget_reached = current.expansion_budget_reached(
                self.config.base_expansion_budget,
                avg_entropy=0.0,  # 局部选择时使用基础预算
                c_puct=self.config.c_puct
            )
            children_full = len(current.children) >= self.config.base_expansion_budget

            if children_full:
                pass  # 子节点满，继续向下
            elif not budget_reached:
                # 找到可扩展节点，返回
                return current, "local"
            # 否则预算已满但子节点未满，继续向下探索

            result = self.selection_strategy.select(current)
            if result is None:
                break

            action, child = result
            if self.verbose and depth < 3:
                print(f"    -> Selected: '{action[:30]}...' (exp_count={child.stats.expansion_count if child.stats else 0}, visits={child.visit_count})")

            current = child
            depth += 1

        # 阶段2: 检查局部选择的结果是否可扩展
        budget_reached = current.expansion_budget_reached(
            self.config.base_expansion_budget,
            avg_entropy=0.0,
            c_puct=self.config.c_puct
        )
        if not current.is_terminal and not budget_reached:
            return current, "local"

        # 阶段3: 全局选择 - 收集所有可扩展节点并按概率选择
        if self.verbose:
            print(f"  [Global Selection] Local search failed (terminal={current.is_terminal}, budget_reached={budget_reached}), "
                  f"falling back to global selection...")

        expandable_nodes, avg_entropy = self._collect_expandable_nodes(self.root)

        if self.verbose:
            print(f"  [Global Selection] Found {len(expandable_nodes)} expandable nodes (avg_entropy={avg_entropy:.3f})")

        if not expandable_nodes:
            if self.verbose:
                print(f"  [Global Selection] No expandable nodes found, search complete!")
            return None, ""

        return self._global_select(expandable_nodes), "global"

    def _expand(self, node: MCTSNode, iter_idx: int):
        """
        Expansion阶段：使用LLM生成候选动作（自适应宽度）- 统一公式版本

        根据当前已有子节点数量，动态调整需要生成的新动作数量：
        - 需要生成数 = base_expansion_budget - 已有子节点数
        - 如果已有足够子节点，则跳过扩展
        - 终止节点不扩展

        每个子节点保存完整的messages对话历史

        统一公式改进：
        - 使用基础扩展预算（_base_expansion_budget）替代n_actions_per_expansion
        - LLM生成参数简化，移除top_p和max_tokens（由模型配置决定）
        """
        # 终止节点不扩展
        if node.is_terminal:
            if self.verbose:
                print(f"  Skipped expansion: node is terminal")
            return

        # 计算需要生成的新动作数量（自适应宽度）
        existing_children = len(node.children)
        n_needed = self.config.base_expansion_budget - existing_children

        if self.verbose and iter_idx <= 5:
            print(f"    - Expansion check: existing_children={existing_children}, "
                  f"base_budget={self.config.base_expansion_budget}, "
                  f"n_needed={n_needed}")

        if n_needed <= 0:
            # 已有足够子节点，无需扩展
            if self.verbose:
                print(f"  Skipped expansion: already has {existing_children} children (need {self.config.base_expansion_budget})")
            return

        # 获取当前节点的messages（作为LLM输入）
        messages = node.messages.copy()

        # 使用LLM生成所需数量的候选回复
        # 统一公式：简化参数，只使用temperature
        results = self.llm_model.generate_multiple(
            messages=messages,
            n=n_needed,
            temperature=self.config.temperature,
        )

        # 解析结果，由环境负责动作解析
        actions_data = []  # [(action, raw_text, log_prob, metadata), ...]
        for result in results:
            try:
                # 环境负责解析动作
                action = self.env.parse_action(result.text)
                actions_data.append((action, result.text, result.log_prob, result.metadata))
            except ValueError:
                continue

        # 如果无法解析任何动作，直接返回（不扩展）
        if not actions_data:
            return

        # 创建子节点并立即执行动作获取状态（标准MCTS做法）
        # 每个动作的prior和entropy独立计算，不基于采样分布
        created_any = False
        skipped_duplicate = 0
        existing_actions = list(node.children.keys())

        if self.verbose and iter_idx <= 10:
            print(f"    - Existing children actions: {existing_actions}")
            print(f"    - Generated actions: {[a for a, _, _, _ in actions_data]}")

        # 预计算从根节点到当前节点的路径，用于环境状态恢复
        path_from_root = self._get_path_from_root(node)

        for action, raw_text, log_prob, metadata in actions_data:
            if action in node.children:
                skipped_duplicate += 1
                if self.verbose and iter_idx <= 10:
                    print(f"    - Skipping duplicate action: '{action}'")
                continue

            # 构建子节点的messages（添加assistant回复）
            child_messages = node.messages + [{"role": "assistant", "content": raw_text}]

            # 克隆环境并恢复到当前节点的状态
            # 关键修复：必须从根节点重放动作到当前节点，确保状态正确
            cloned_env = self.env.clone()
            try:
                # 重放从根节点到当前节点的所有动作
                for path_action in path_from_root:
                    _, _, done_temp, _ = cloned_env.step(path_action)
                    if done_temp:
                        # 如果路径上某个动作导致终止，说明状态有问题
                        if self.verbose:
                            print(f"    - Warning: Path action '{path_action}' caused termination during replay")
                        break

                # 执行新动作获取真实状态
                obs, reward, done, info = cloned_env.step(action)
                child_messages.append({"role": "user", "content": obs})
            finally:
                cloned_env.close()

            # 计算该动作的entropy和先验概率
            # API模型: log_prob=0, entropy=0, prior=1.0
            # VLLM模型: 使用返回的详细统计信息
            #   - 优先使用 length_normalized_prior（带长度正则化的先验）
            #   - 其次使用标准的 exp(log_prob)
            #   - entropy 使用 metadata 中的 entropy（基于token分布计算）
            import math
            if log_prob < 0:
                # VLLM模型：从metadata中获取详细统计
                # 熵：基于token级别分布计算的平均熵
                action_entropy = metadata.get("entropy", -log_prob)

                # 先验：优先使用长度正则化的先验，其次使用标准先验
                length_normalized_prior = metadata.get("length_normalized_prior", 0.0)
                if length_normalized_prior > 0:
                    prior = length_normalized_prior
                else:
                    # 回退到标准先验计算
                    prior = math.exp(log_prob)
            else:
                # API模型默认均匀先验
                prior = 1.0
                action_entropy = 0.0

            child = node.add_child(
                action=action,
                raw_action=raw_text,
                state=obs,  # 立即填充状态
                prior=prior,  # 使用LLM的生成概率作为先验（支持长度正则化）
                entropy=action_entropy,
                log_prob=log_prob,
                messages=child_messages,
                llm_result=metadata  # 保存完整的metadata供后续使用
            )
            child.reward = reward
            child.is_terminal = done
            child.is_success = done and (reward > 0)  # 修复：正确标记成功节点
            child.stats.expansion_entropy = action_entropy
            child.stats.created_at = iter_idx
            created_any = True

        # 增加扩展预算计数（根据实际生成的动作数量增加，无论是否创建了新子节点）
        # 这解决了 LLM 生成重复动作导致的无限扩展问题
        node.stats.expansion_count += len(actions_data)

        if created_any:
            node.stats.expanded_at = iter_idx

        # 显示扩展统计信息（统一公式版本）
        if self.verbose:
            new_children = len(node.children) - existing_children
            # 统一公式：使用基础预算和熵自适应分配
            expansion_budget_status = f"{node.stats.expansion_count}/{self.config.base_expansion_budget}"
            print(f"  Expanded node: requested={n_needed}, generated={len(actions_data)}, "
                  f"duplicates_skipped={skipped_duplicate}, new_children={new_children}, total_children={len(node.children)}, "
                  f"expansion_count={expansion_budget_status}")
            if new_children == 0 and skipped_duplicate > 0:
                print(f"    WARNING: All generated actions were duplicates! Budget still increased to {node.stats.expansion_count}")

    def _evaluate(self, node: MCTSNode) -> float:
        """
        Evaluation阶段：评估节点价值

        使用LLM评估状态价值，而不是随机模拟
        """
        if node.is_terminal:
            # 终止节点的价值基于奖励
            return node.reward

        return 0.0

    def _backup(self, node: MCTSNode, value: float):
        """
        Backup阶段：标准回溯更新

        从叶子节点回溯到根节点，更新路径上的统计信息
        使用标准gamma衰减
        """
        current = node
        discount = 1.0

        while current is not None:
            current.visit_count += 1
            current.value_sum += discount * value

            # 加入即时奖励
            value = current.reward + self.config._gamma * value
            discount *= self.config._gamma

            current = current.parent

    def _backup_golden(self, node: MCTSNode, value: float):
        """
        黄金轨迹专用回传：使用更慢的衰减，让深层节点保留更多价值

        核心设计：黄金轨迹（SFT轨迹）是成功路径，其价值应该通过backup回传到所有SFT节点。
        深层SFT节点通过价值回传自然获得更高的Q值，从而在UCT选择中被优先。

        特点：
        1. 使用 golden_gamma = 0.95（比标准gamma=0.99更慢衰减）
        2. 深层节点保留更多终端价值
        3. 不需要额外的golden_bonus、depth_factor等参数

        Args:
            node: 起始节点（通常是成功终止节点）
            value: 要回传的价值
        """
        current = node
        golden_gamma = self.config._golden_gamma  # 更慢的衰减

        while current is not None:
            current.visit_count += 1
            current.value_sum += value

            # 使用更慢的衰减，让深层节点保留更多价值
            value = current.reward + golden_gamma * value

            current = current.parent

    def _compute_sft_action_stats(self, messages: List[Dict[str, str]], action: str, step_idx: int = 0) -> Tuple[float, float, float, Dict]:
        """
        使用LLM模型计算SFT动作的概率统计信息

        该方法使用 compute_logprob 直接计算给定 SFT 动作的 log probability 和 entropy，
        而不需要重新生成。这是计算 SFT 轨迹概率的正确方法。

        Args:
            messages: 到达当前节点的对话历史
            action: SFT轨迹中的动作
            step_idx: 当前步骤索引（用于日志）

        Returns:
            (log_prob, entropy, prior, metadata): 对数概率、熵、先验概率和元数据
        """
        try:
            # 使用 compute_logprob 计算给定 action 的概率
            result = self.llm_model.compute_logprob(
                messages=messages,
                response=action,
            )

            # 提取概率信息
            log_prob = result.get("log_prob", 0.0)
            entropy = result.get("entropy", 0.0)
            prior = result.get("length_normalized_prior", 0.8)

            # 确保 prior 有效
            if prior <= 0 or prior > 1:
                # 如果 prior 无效，从 log_prob 计算
                if log_prob < 0:
                    import math
                    prior = math.exp(log_prob)
                else:
                    prior = 0.8  # 默认高先验

            if self.verbose:
                print(f"    Step {step_idx}: log_prob={log_prob:.4f}, entropy={entropy:.4f}, prior={prior:.4f}")

            return log_prob, entropy, prior, result

        except Exception as e:
            if self.verbose:
                print(f"  Warning: Failed to compute stats for SFT action at step {step_idx}: {e}")
            # 返回默认值（SFT动作赋予较高先验）
            return 0.0, 0.0, 0.8, {}

    def _build_tree_from_sft(self, sft_trajectory: List[Tuple[str, str]], initial_messages: List[Dict[str, str]]):
        """
        从SFT轨迹构建初始树 - 统一公式版本（支持SFT节点分支预算分配）

        SFT轨迹格式: [(next_observation, full_action), ...]
        - next_observation: 执行动作后的环境反馈
        - full_action: 完整的gpt回复（包含Thought和Action）

        对于SFT轨迹中的每一步：
        1. 从full_action中提取可执行的动作（Action: xxx）
        2. 使用LLM模型计算动作的log_prob、熵、先验概率
        3. 执行动作获取真实状态
        4. 创建子节点并填充状态、奖励、终止标志、概率信息

        关键改进（统一公式）：
        - SFT节点使用基于熵归一化分配的branch_budget（与non-SFT节点分开）
        - 深层SFT节点通过_backup_golden自然获得更高Q值
        - non-SFT节点使用熵自适应预算

        Args:
            sft_trajectory: [(next_observation, full_action), ...]
            initial_messages: 初始messages（系统提示词 + OK + 初始观察）
        """
        if self.verbose:
            print(f"[*] Building tree from SFT trajectory ({len(sft_trajectory)} steps)")
            print(f"  Computing LLM probabilities for each SFT action...")
            print(f"  Total SFT branch budget: {self.config.sft_branch_budget} (will be allocated based on entropy)")
            print(f"  Non-SFT nodes will use base_expansion_budget={self.config.base_expansion_budget} with entropy adaptation")

        # 第一步：收集所有节点的熵信息（用于预算分配）
        entropy_list = []
        messages_temp = initial_messages.copy()
        for i, (next_obs, full_action) in enumerate(sft_trajectory[:self.config.max_depth]):
            _, entropy, _, _ = self._compute_sft_action_stats(messages_temp, full_action, step_idx=i)
            entropy_list.append((i, entropy))
            messages_temp.append({"role": "assistant", "content": full_action})
            messages_temp.append({"role": "user", "content": next_obs})

        # 第二步：根据熵分配SFT分支预算（归一化到所有SFT节点的总熵）
        total_entropy = sum(e for _, e in entropy_list)
        branch_budgets = {}
        if total_entropy > 0:
            for i, entropy in entropy_list:
                # 基于熵的权重归一化分配sft_branch_budget，最小保证1.0
                budget = max(1.0, self.config.sft_branch_budget * entropy / total_entropy)
                branch_budgets[i] = budget
        else:
            # 如果总熵为0，平均分配
            for i, _ in entropy_list:
                branch_budgets[i] = self.config.sft_branch_budget / len(entropy_list)

        if self.verbose:
            print(f"  Branch budget allocation (based on entropy):")
            for i, (idx, entropy) in enumerate(entropy_list):
                print(f"    Step {idx}: entropy={entropy:.4f}, budget={branch_budgets[idx]:.2f}")

        current = self.root
        messages = initial_messages.copy()
        self.root.is_golden_path = True  # 根节点是黄金轨迹起点
        # 根节点的分支预算设为第一个节点的预算
        if 0 in branch_budgets:
            self.root.stats.branch_budget = branch_budgets[0]
        self.root.stats.expansion_count = 0  # 根节点初始扩展计数为0
        self.golden_path_nodes = [self.root]  # 黄金轨迹从根节点开始

        # 克隆环境以执行SFT轨迹动作
        cloned_env = self.env.clone()

        for i, (next_obs, full_action) in enumerate(sft_trajectory[:self.config.max_depth]):
            # 从full_action中提取可执行的动作
            try:
                parsed_action = self.env.parse_action(full_action)
            except ValueError as e:
                if self.verbose:
                    print(f"  Warning: Failed to parse action at step {i}: {e}")
                continue

            # 使用LLM模型计算SFT动作的概率统计（使用full_action计算概率）
            log_prob, entropy, prior, metadata = self._compute_sft_action_stats(messages, full_action, step_idx=i)

            # 添加子节点（使用full_action作为raw_action，parsed_action作为action）
            child_messages = messages + [{"role": "assistant", "content": full_action}]

            # 执行解析后的动作获取真实状态
            actual_next_obs, reward, done, info = cloned_env.step(parsed_action)

            # 调试：对比 SFT 数据中的观察和实际执行的观察
            if self.verbose:
                obs_match = (next_obs.strip() == actual_next_obs.strip())
                if not obs_match:
                    print(f"  [WARNING] Step {i+1}: Observation mismatch!")
                    print(f"    SFT obs (first 100 chars): {next_obs[:100]}")
                    print(f"    Actual obs (first 100 chars): {actual_next_obs[:100]}")
                    # 检查是否只是空白字符差异
                    if next_obs.replace(' ', '').replace('\n', '') == actual_next_obs.replace(' ', '').replace('\n', ''):
                        print(f"    -> Only whitespace difference, continuing...")
                    else:
                        print(f"    -> Content difference detected!")

            # 使用实际执行的观察（而不是 SFT 数据中的观察）
            # 这样可以确保后续的 MCTS 搜索基于真实的环境状态
            child_messages.append({"role": "user", "content": actual_next_obs})

            child = current.add_child(
                action=parsed_action,  # 解析后的动作（用于执行）
                raw_action=full_action,  # 完整的gpt回复（包含Thought）
                state=actual_next_obs,  # 填充真实状态
                prior=prior,  # 使用LLM计算的先验概率
                entropy=entropy,  # 使用LLM计算的熵
                log_prob=log_prob,  # 使用LLM计算的log_prob
                messages=child_messages,
                llm_result=metadata,  # 保存完整的metadata
            )
            child.stats.depth = i + 1
            child.stats.created_at = 0
            child.stats.expansion_entropy = entropy  # 记录扩展时的熵
            child.stats.expansion_count = 0  # SFT轨迹节点初始扩展计数为0
            # 为SFT轨迹节点分配基于熵的分支预算
            if (i + 1) in branch_budgets:
                child.stats.branch_budget = branch_budgets[i + 1]
            child.reward = reward
            child.is_terminal = done
            child.is_golden_path = True  # 标记为黄金轨迹节点
            child.visit_count = 1  # 标记为已访问，使其可以在 MCTS 中被扩展

            # 记录黄金轨迹节点
            self.golden_path_nodes.append(child)

            current = child
            messages = child_messages

            if self.verbose:
                print(f"  Step {i+1}: action='{parsed_action[:50]}...', "
                      f"reward={reward:.2f}, done={done}, "
                      f"log_prob={log_prob:.4f}, entropy={entropy:.4f}, prior={prior:.4f}")

            # 如果已终止，停止构建并标记为成功
            if done:
                # SFT轨迹是专家成功轨迹，所以终止节点标记为成功
                child.is_success = True
                if self.verbose:
                    print(f"  [+] SFT trajectory completed successfully at step {i+1}, final_reward={reward:.2f}")
                break

        cloned_env.close()

        # 设置黄金路径深度参考值（用于黄金轨迹加成计算）
        max_golden_depth = self._get_max_golden_depth()
        for node in self.golden_path_nodes:
            node.golden_depth_ref = max_golden_depth
        self.root.golden_depth_ref = max_golden_depth  # 根节点也要设置

        # ===== 关键：黄金轨迹价值回传，使深层SFT节点获得更高Q值 =====
        # SFT轨迹是成功轨迹，从最后一个节点使用专用backup回传价值
        if current.is_terminal and current.reward > 0:
            # 使用_backup_golden，让深层节点保留更多价值
            self._backup_golden(current, current.reward)
            if self.verbose:
                print(f"  [Golden Value Backup] Backpropagating reward={current.reward:.2f} from terminal node")
                print(f"  [Golden Value Backup] Using golden_gamma={self.config._golden_gamma} (slower decay)")

        # 打印SFT节点信息（包含分支预算）
        if self.verbose:
            print(f"\n[+] Golden Path Nodes (value backup applied):")
            for i, node in enumerate(self.golden_path_nodes):
                depth = node.stats.depth if node.stats else 0
                budget = node.stats.branch_budget if node.stats else 0
                expansion_count = node.stats.expansion_count if node.stats else 0
                q_val = node.q_value
                visits = node.visit_count
                entropy = node.action_entropy
                golden_bonus = node.get_golden_bonus()
                status = "✓" if expansion_count < budget else "✗"
                print(f"    Step {i} (depth={depth}): budget={budget:.2f}, used={expansion_count}, "
                      f"Q={q_val:.3f}, visits={visits}, entropy={entropy:.4f}, "
                      f"golden_bonus={golden_bonus:.2f} [{status}]")

        if self.verbose:
            print(f"\n[+] Built tree with {self.root.tree_size()} nodes, depth {current.stats.depth}")
            print(f"[+] Golden path depth reference: {max_golden_depth}")

    def get_top_actions(self, n: int = 5) -> List[Tuple[str, int, float, float]]:
        """
        获取访问次数最多的前N个节点（全树范围）

        Returns:
            [(action, visits, q_value, prior), ...]
        """
        if not self.root:
            return []

        all_nodes = []
        def collect(node: MCTSNode):
            if node.action is not None:
                all_nodes.append((node.action, node.visit_count, node.q_value, node.prior))
            for child in node.children.values():
                collect(child)
        collect(self.root)

        all_nodes.sort(key=lambda x: x[1], reverse=True)
        return all_nodes[:n]

    def get_golden_path_node_ids(self) -> List[str]:
        """
        获取黄金轨迹节点的ID列表（用于可视化）

        Returns:
            黄金轨迹节点的节点ID列表（从根节点开始）
        """
        if not self.root:
            return []

        # 遍历树，收集黄金轨迹节点的ID
        golden_ids = []

        def traverse(node: MCTSNode, node_id: str = "0"):
            if node.is_golden_path:
                golden_ids.append(node_id)
            for i, (action, child) in enumerate(node.children.items()):
                child_id = f"{node_id}_{i}"
                traverse(child, child_id)

        traverse(self.root)
        return golden_ids

    def _print_search_summary(self):
        """打印搜索摘要"""
        print("\n" + "="*60)
        print("LLM-MCTS Search Summary")
        print("="*60)
        print(f"Simulations: {self.stats.n_simulations}")
        print(f"Total time: {self.stats.total_time:.2f}s")
        print(f"Avg iteration time: {self.stats.avg_iteration_time*1000:.2f}ms")
        print(f"Tree size: {self.stats.tree_size} nodes")
        print(f"Tree depth: {self.stats.tree_depth}")
        print(f"Avg expansion entropy: {self.stats.expansion_entropy_sum / max(1, self.stats.n_simulations):.3f}")
        print(f"\nTop 5 actions:")
        for i, (action, visits, q_val, prior) in enumerate(self.get_top_actions(5), 1):
            print(f"  {i}. {action[:40]:40s} | visits={visits:4d} | Q={q_val:.3f} | P={prior:.3f}")
        print("="*60)
