"""
MCTS树节点实现
包含LLM生成动作的概率和熵信息，以及messages格式的对话历史
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, List, Any, Tuple


@dataclass
class NodeStatistics:
    """节点统计信息"""
    created_at: int = 0          # 创建时的模拟次数
    expanded_at: int = 0         # 扩展时的模拟次数
    depth: int = 0               # 节点深度
    expansion_entropy: float = 0.0  # 扩展时的熵值
    max_prob: float = 0.0        # 扩展时的最大概率
    expansion_count: int = 0     # 扩展次数（解决重复动作导致的无限扩展问题）
    branch_budget: float = 0.0   # 节点分支预算（SFT节点基于熵分配，非SFT节点使用基础预算）


@dataclass
class MCTSNode:
    """
    MCTS树节点（适用于LLM-based MCTS）

    每个节点代表一个环境状态，记录：
    - 访问统计（visit_count, value_sum）
    - LLM生成信息（action_probs, entropy）
    - messages格式的对话历史
    - 树结构（parent, children）
    """

    # 基本信息
    state: Optional[str] = None           # 环境状态(观察)
    parent: Optional['MCTSNode'] = None   # 父节点
    children: Dict[str, 'MCTSNode'] = field(default_factory=dict)  # 子节点
    action: Optional[str] = None          # 到达该节点的动作（解析后的动作）
    raw_action: Optional[str] = None      # LLM生成的原始动作文本

    # MCTS统计
    visit_count: int = 0                  # 访问次数 N(s, a)
    value_sum: float = 0.0                # 价值总和 Q(s, a)

    # LLM生成信息
    prior: float = 1.0                    # 先验概率 P(s, a)
    action_entropy: float = 0.0           # 扩展时的熵
    action_log_prob: float = 0.0          # 动作的对数概率
    llm_result: Optional[Any] = None      # 完整的LLM生成结果

    # messages格式的对话历史
    messages: List[Dict[str, str]] = field(default_factory=list)  # 到达该节点时的完整对话

    # 环境信息
    reward: float = 0.0                   # 即时奖励
    is_terminal: bool = False             # 是否终止状态

    # 统计信息
    stats: NodeStatistics = field(default_factory=NodeStatistics)

    # 扩展信息
    info: Dict[str, Any] = field(default_factory=dict)

    # 黄金轨迹标记（用于可视化SFT轨迹）
    is_golden_path: bool = False

    # 成功标记（用于标记SFT成功轨迹的终止节点）
    is_success: bool = False

    # 黄金路径深度参考（用于动态深度阈值，由searcher设置）
    golden_depth_ref: int = 0

    def __post_init__(self):
        """初始化后处理"""
        if self.children is None:
            self.children = {}
        if self.messages is None:
            self.messages = []
        if self.stats is None:
            parent_depth = self.parent.stats.depth if self.parent and self.parent.stats else -1
            self.stats = NodeStatistics(depth=parent_depth + 1)
        if self.info is None:
            self.info = {}

    @property
    def q_value(self) -> float:
        """
        Q值: 平均价值

        Returns:
            节点的平均回报
        """
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    @property
    def is_leaf(self) -> bool:
        """是否为叶子节点（未扩展）"""
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        """是否为根节点"""
        return self.parent is None

    def expansion_budget_reached(self, base_budget: int, avg_entropy: float = 0.0, c_puct: float = 1.414) -> bool:
        """
        检查扩展预算是否已达到上限 - 支持SFT节点和非SFT节点分别分配

        预算分配策略：
        1. SFT节点（branch_budget > 0）：使用预设的分支预算（基于熵归一化分配）
           Budget_SFT(node) = branch_budget（在_build_tree_from_sft中基于熵分配）

        2. 非SFT节点（branch_budget = 0）：使用熵自适应预算
           Budget_non_SFT(node) = max(1, base_budget * H(node) / H_avg * c_puct)

        Args:
            base_budget: 非SFT节点的基础预算
            avg_entropy: 可扩展节点的平均熵（用于非SFT节点预算计算）
            c_puct: UCT探索系数

        Returns:
            True if expansion_count >= budget_limit
        """
        # SFT节点：使用预设的branch_budget（在_build_tree_from_sft中分配）
        if self.stats.branch_budget > 0:
            return self.stats.expansion_count >= self.stats.branch_budget

        # 非SFT节点：使用熵自适应预算
        if avg_entropy <= 0 or self.action_entropy <= 0:
            budget_limit = max(1, base_budget)
        else:
            # 熵高的节点（不确定性高）自动获得更多预算
            entropy_ratio = self.action_entropy / avg_entropy
            budget_limit = max(1, base_budget * entropy_ratio * c_puct)

        return self.stats.expansion_count >= budget_limit

    def get_golden_bonus(self) -> float:
        """
        黄金轨迹基础加成 B(node)

        B(node) = 1 + (is_golden_path ? min(1.0, depth/golden_depth) : 0)

        黄金轨迹节点获得基础加成，深层节点加成更高（最多2.0倍）

        Returns:
            基础加成系数
        """
        if not self.is_golden_path:
            return 1.0  # 非黄金轨迹节点无加成

        # 黄金轨迹节点获得基础加成，深层节点加成更高
        depth = self.stats.depth if self.stats else 0
        golden_depth = max(1, self.golden_depth_ref)
        relative_depth = depth / golden_depth

        # 1.0 到 4.0 的线性加成，深层SFT节点获得更强吸引力
        return 1.0 + min(3.0, relative_depth * 3.0)

    def uct_score(self, parent_visits: int, c_puct: float = 1.414) -> float:
        """
        UCT分数计算（Upper Confidence Bound for Trees）- 统一公式

        Score(node) = Q(node) + c_puct * B(node) * sqrt(ln(N_parent) / N_node)

        其中：
        - Q(node) = value_sum / visit_count（平均价值，通过backup回传）
        - B(node) = 1 + (is_golden_path ? min(1.0, depth/golden_depth) : 0)（黄金轨迹基础加成）
        - N_parent = 父节点访问次数
        - N_node = 节点访问次数

        关键特性：
        1. 深层SFT节点通过黄金轨迹价值回传自然获得更高Q值
        2. B(node)提供额外的基础加成，但不像旧版本那样复杂
        3. 移除硬编码的深度阈值和失败惩罚

        Args:
            parent_visits: 父节点访问次数 N(s)
            c_puct: UCT探索系数

        Returns:
            UCT分数
        """
        if self.visit_count == 0:
            return float('inf')

        # 利用项: Q值（黄金轨迹价值回传使深层SFT节点Q值更高）
        exploitation = self.q_value

        # 黄金轨迹基础加成 B(node)
        golden_bonus = self.get_golden_bonus()

        # 探索项: c_puct * B(node) * sqrt(ln(N_parent) / N_node)
        # 注意：移除了sqrt(2)因子，将其吸收到c_puct中
        exploration = c_puct * golden_bonus * math.sqrt(
            math.log(parent_visits) / self.visit_count
        )

        return exploitation + exploration

    def puct_score(self, parent_visits: int, c_puct: float = 1.0) -> float:
        """
        PUCT分数计算（Predictor + UCT）- 统一公式版本

        统一公式：
        Score(node) = Q(node) + c_puct * B(node) * P(node) * sqrt(N_parent) / (1 + N_node)

        其中：
        - Q(node) = value_sum / visit_count（平均价值，通过backup回传）
        - B(node) = 1 + (is_golden_path ? min(1.0, depth/golden_depth) : 0)（黄金轨迹基础加成）
        - P(node) = LLM生成的先验概率
        - N_parent = 父节点访问次数
        - N_node = 节点访问次数

        与标准PUCT的区别：
        - 添加了黄金轨迹基础加成B(node)
        - 深层SFT节点通过价值回传自然获得更高Q值
        - B(node)提供额外的基础加成，鼓励探索黄金路径

        Args:
            parent_visits: 父节点访问次数 N(s)
            c_puct: 探索系数

        Returns:
            PUCT分数
        """
        if self.visit_count == 0:
            return float('inf')

        # 利用项: Q值（黄金轨迹价值回传使深层SFT节点Q值更高）
        exploitation = self.q_value

        # 黄金轨迹基础加成 B(node)
        golden_bonus = self.get_golden_bonus()

        # 探索项: c_puct * B(node) * P * sqrt(N_parent) / (1 + N_node)
        exploration = c_puct * golden_bonus * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)

        return exploitation + exploration

    def get_action_score_info(self) -> Dict[str, Any]:
        """获取动作评分详细信息"""
        return {
            "action": self.action,
            "raw_action": self.raw_action,
            "q_value": self.q_value,
            "visit_count": self.visit_count,
            "prior": self.prior,
            "entropy": self.action_entropy,
            "log_prob": self.action_log_prob,
        }

    def to_dict(self) -> Dict[str, Any]:
        """
        将节点转换为字典（用于序列化）

        Returns:
            节点信息的字典表示
        """
        return {
            "action": self.action,
            "raw_action": self.raw_action,
            "state": self.state[:500] if self.state else None,  # 限制长度
            "visit_count": self.visit_count,
            "value_sum": self.value_sum,
            "q_value": self.q_value,
            "prior": self.prior,
            "action_entropy": self.action_entropy,
            "action_log_prob": self.action_log_prob,
            "reward": self.reward,
            "is_terminal": self.is_terminal,
            "messages": self.messages,
            "stats": {
                "depth": self.stats.depth,
                "created_at": self.stats.created_at,
                "expanded_at": self.stats.expanded_at,
                "expansion_entropy": self.stats.expansion_entropy,
            },
            "info": self.info,
            "is_golden_path": self.is_golden_path,
            "is_success": self.is_success,
            "golden_depth_ref": self.golden_depth_ref,
            "children_actions": list(self.children.keys()),
        }

    def best_child(self, criterion: str = "visit") -> Optional['MCTSNode']:
        """
        获取最佳子节点

        Args:
            criterion: 选择标准 ("visit", "value", "uct", "puct")

        Returns:
            最佳子节点，无子节点返回None
        """
        if not self.children:
            return None

        if criterion == "visit":
            return max(self.children.values(), key=lambda n: n.visit_count)
        elif criterion == "value":
            return max(self.children.values(), key=lambda n: n.q_value)
        elif criterion == "uct":
            return max(
                self.children.values(),
                key=lambda n: n.uct_score(self.visit_count)
            )
        elif criterion == "puct":
            return max(
                self.children.values(),
                key=lambda n: n.puct_score(self.visit_count)
            )
        else:
            raise ValueError(f"未知选择标准: {criterion}")

    def add_child(
        self,
        action: str,
        raw_action: str = None,
        state: Optional[str] = None,
        prior: float = 1.0,
        entropy: float = 0.0,
        log_prob: float = 0.0,
        messages: Optional[List[Dict[str, str]]] = None,
        llm_result: Optional[Any] = None,
    ) -> 'MCTSNode':
        """
        添加子节点（带LLM概率信息）

        Args:
            action: 解析后的动作
            raw_action: LLM生成的原始文本
            state: 状态（可选）
            prior: 先验概率
            entropy: 熵值
            log_prob: 对数概率
            messages: 到达该节点时的对话历史
            llm_result: 完整的LLM生成结果

        Returns:
            创建的子节点
        """
        if action in self.children:
            return self.children[action]

        child = MCTSNode(
            state=state,
            parent=self,
            action=action,
            raw_action=raw_action,
            prior=prior,
            action_entropy=entropy,
            action_log_prob=log_prob,
            golden_depth_ref=self.golden_depth_ref,  # 继承父节点的黄金路径深度参考
            messages=messages if messages else [],
            llm_result=llm_result,
            stats=NodeStatistics(depth=self.stats.depth + 1 if self.stats else 1)
        )
        self.children[action] = child
        return child

    def get_path_to_root(self) -> List['MCTSNode']:
        """获取从当前节点到根节点的路径"""
        path = [self]
        current = self
        while current.parent is not None:
            current = current.parent
            path.append(current)
        return path

    def get_trajectory_to_root(self) -> List[Tuple[str, str]]:
        """获取从根到当前节点的(动作, 状态)序列"""
        path = self.get_path_to_root()
        path.reverse()  # 从根到当前

        trajectory = []
        for node in path:
            if node.action is not None:  # 跳过根节点
                trajectory.append((node.action, node.state))
        return trajectory

    def get_messages_history(self) -> List[Dict[str, str]]:
        """
        获取到达当前节点的完整messages历史

        Returns:
            messages列表
        """
        return self.messages

    def tree_size(self) -> int:
        """计算以当前节点为根的子树大小"""
        size = 1
        for child in self.children.values():
            size += child.tree_size()
        return size

    def tree_depth(self) -> int:
        """计算以当前节点为根的子树深度"""
        if not self.children:
            return 0
        return 1 + max(child.tree_depth() for child in self.children.values())

    def get_all_nodes(self) -> List['MCTSNode']:
        """获取子树中的所有节点"""
        nodes = [self]
        for child in self.children.values():
            nodes.extend(child.get_all_nodes())
        return nodes

    def get_all_nodes_dict(self) -> List[Dict[str, Any]]:
        """获取子树中所有节点的字典表示"""
        return [node.to_dict() for node in self.get_all_nodes()]

    def __repr__(self) -> str:
        return (
            f"MCTSNode("
            f"action={self.action}, "
            f"visits={self.visit_count}, "
            f"Q={self.q_value:.3f}, "
            f"P={self.prior:.3f}, "
            f"entropy={self.action_entropy:.3f}, "
            f"children={len(self.children)}, "
            f"terminal={self.is_terminal}"
            f")"
        )
