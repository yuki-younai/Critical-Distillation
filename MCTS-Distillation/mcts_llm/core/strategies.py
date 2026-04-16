"""
MCTS策略实现
包含选择策略（UCT、PUCT等）
"""

from abc import ABC, abstractmethod
import math
from typing import Optional, Tuple, TYPE_CHECKING, List

if TYPE_CHECKING:
    from .node import MCTSNode


class SelectionStrategy(ABC):
    """选择策略基类"""

    @abstractmethod
    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """
        从当前节点选择最佳子节点

        Args:
            node: 当前节点

        Returns:
            (action, child_node) 或 None（无子节点）
        """
        pass

    @abstractmethod
    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """
        获取节点评分

        Args:
            node: 节点
            parent_visits: 父节点访问次数

        Returns:
            评分值
        """
        pass


class UCTSelection(SelectionStrategy):
    """
    UCT选择策略（Upper Confidence Bound for Trees）

    公式: UCT = Q + c * sqrt(2 * ln(N_parent) / N_node)

    特点:
    - 平衡探索与利用
    - 不依赖先验知识
    - 理论上保证渐进最优
    """

    def __init__(self, c_puct: float = 1.414):
        """
        Args:
            c_puct: 探索系数，越大越倾向探索
                   默认值1.414 = sqrt(2)，理论最优
        """
        self.c_puct = c_puct

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """获取UCT分数"""
        return node.uct_score(parent_visits, self.c_puct)

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """
        选择UCT分数最高的子节点
        """
        if not node.children:
            return None

        best_action = None
        best_score = -float('inf')

        for action, child in node.children.items():
            score = child.uct_score(node.visit_count, self.c_puct)
            if score > best_score:
                best_score = score
                best_action = action

        if best_action is None:
            return None

        return best_action, node.children[best_action]


class PUCTSelection(SelectionStrategy):
    """
    PUCT选择策略（Predictor + UCT / AlphaZero风格）

    公式: PUCT = Q + c * P * sqrt(N_parent) / (1 + N_node)

    特点:
    - 结合先验概率P(s,a)
    - 适合有良好先验的情况（如LLM生成的概率）
    - 初期更依赖先验，后期更依赖经验

    与UCT的区别:
    - UCT探索项: sqrt(ln(N_parent) / N_node)
    - PUCT探索项: P * sqrt(N_parent) / (1 + N_node)
    """

    def __init__(self, c_puct: float = 1.0):
        """
        Args:
            c_puct: 探索系数，控制先验与经验的平衡
        """
        self.c_puct = c_puct

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """获取PUCT分数"""
        return node.puct_score(parent_visits, self.c_puct)

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """
        选择PUCT分数最高的子节点
        """
        if not node.children:
            return None

        best_action = None
        best_score = -float('inf')

        for action, child in node.children.items():
            score = child.puct_score(node.visit_count, self.c_puct)
            if score > best_score:
                best_score = score
                best_action = action

        if best_action is None:
            return None

        return best_action, node.children[best_action]


class RandomPUCTSelection(SelectionStrategy):
    """
    基于概率分布的PUCT随机选择策略

    不同于标准PUCT选择分数最高的子节点，此策略将PUCT分数
    通过softmax转换为概率分布，然后按概率随机采样选择子节点。

    公式:
    - PUCT = Q + c * P * sqrt(N_parent) / (1 + N_node)
    - prob_i = exp(PUCT_i / temperature) / sum(exp(PUCT_j / temperature))

    特点:
    - 增加探索多样性，避免总是选择同一分支
    - temperature控制随机性：越高越随机，越低越倾向高分
    - 适合需要更多探索的场景

    Args:
        c_puct: PUCT探索系数
        temperature: softmax温度参数，默认1.0
    """

    def __init__(self, c_puct: float = 1.0, temperature: float = 1.0):
        self.c_puct = c_puct
        self.temperature = temperature

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """获取PUCT分数"""
        return node.puct_score(parent_visits, self.c_puct)

    def _softmax(self, scores: List[float]) -> List[float]:
        """
        计算softmax概率分布（数值稳定版本）

        Args:
            scores: 原始分数列表

        Returns:
            概率分布列表
        """
        if not scores:
            return []

        # 处理无穷大分数（未访问节点）
        # 将所有无穷大分数设为相同的高值，确保它们有相同的选中概率
        max_finite = max((s for s in scores if s != float('inf')), default=100.0)
        adjusted_scores = []
        for s in scores:
            if s == float('inf'):
                adjusted_scores.append(max_finite + 100.0)  # 给未访问节点高优先级
            else:
                adjusted_scores.append(s)

        # 数值稳定的softmax: 减去最大值
        max_score = max(adjusted_scores)
        exp_scores = [math.exp((s - max_score) / self.temperature) for s in adjusted_scores]
        sum_exp = sum(exp_scores)

        return [e / sum_exp for e in exp_scores]

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """
        按PUCT分数的softmax概率分布随机选择子节点
        """
        if not node.children:
            return None

        # 收集所有子节点的action和PUCT分数
        actions = list(node.children.keys())
        scores = [
            child.puct_score(node.visit_count, self.c_puct)
            for child in node.children.values()
        ]

        # 计算softmax概率
        probabilities = self._softmax(scores)

        # 按概率随机选择
        import random
        selected_idx = random.choices(range(len(actions)), weights=probabilities, k=1)[0]
        selected_action = actions[selected_idx]

        return selected_action, node.children[selected_action]


class GreedySelection(SelectionStrategy):
    """
    贪婪选择策略

    总是选择当前Q值最高的子节点
    无探索，只利用
    """

    def __init__(self):
        pass

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """获取Q值"""
        return node.q_value

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """选择Q值最高的子节点"""
        if not node.children:
            return None

        best_action = max(
            node.children.items(),
            key=lambda x: x[1].q_value
        )[0]

        return best_action, node.children[best_action]


class EpsilonGreedySelection(SelectionStrategy):
    """
    Epsilon-贪婪选择策略

    以epsilon概率随机选择，以1-epsilon概率选择最优
    """

    def __init__(self, epsilon: float = 0.1, use_uct: bool = True, c_puct: float = 1.414):
        """
        Args:
            epsilon: 随机选择概率
            use_uct: 是否使用UCT选择最优，否则使用Q值
            c_puct: UCT探索系数
        """
        self.epsilon = epsilon
        self.use_uct = use_uct
        self.c_puct = c_puct

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """获取分数"""
        if self.use_uct:
            return node.uct_score(parent_visits, self.c_puct)
        return node.q_value

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """epsilon-贪婪选择"""
        import random

        if not node.children:
            return None

        if random.random() < self.epsilon:
            # 随机选择
            action = random.choice(list(node.children.keys()))
        else:
            # 贪婪选择
            if self.use_uct:
                best_action = None
                best_score = -float('inf')
                for action, child in node.children.items():
                    score = child.uct_score(node.visit_count, self.c_puct)
                    if score > best_score:
                        best_score = score
                        best_action = action
                action = best_action
            else:
                action = max(
                    node.children.items(),
                    key=lambda x: x[1].q_value
                )[0]

        return action, node.children.get(action)


class ThompsonSamplingSelection(SelectionStrategy):
    """
    Thompson Sampling选择策略

    使用Beta分布采样进行选择
    适合奖励为二元（0/1）的场景
    """

    def __init__(self):
        try:
            from scipy.stats import beta
            self.beta = beta
            self.has_scipy = True
        except ImportError:
            self.has_scipy = False
            print("Warning: scipy not available, falling back to UCT")
            self.fallback = UCTSelection()

    def get_score(self, node: 'MCTSNode', parent_visits: int) -> float:
        """获取Thompson采样分数"""
        if not self.has_scipy or node.visit_count == 0:
            return float('inf')

        # 假设奖励在[0,1]之间
        successes = node.value_sum
        failures = node.visit_count - successes
        return self.beta.rvs(successes + 1, failures + 1)

    def select(self, node: 'MCTSNode') -> Optional[Tuple[str, 'MCTSNode']]:
        """Thompson Sampling选择"""
        if not self.has_scipy:
            return self.fallback.select(node)

        if not node.children:
            return None

        best_action = None
        best_sample = -float('inf')

        for action, child in node.children.items():
            if child.visit_count == 0:
                sample = float('inf')
            else:
                successes = child.value_sum
                failures = child.visit_count - successes
                sample = self.beta.rvs(successes + 1, failures + 1)

            if sample > best_sample:
                best_sample = sample
                best_action = action

        return best_action, node.children.get(best_action)

# ====== 全局选择工具 ======
from typing import List, Callable, Optional as _Optional

def _collect_non_terminal_nodes(root: 'MCTSNode') -> List['MCTSNode']:
    """收集整棵树的非终止节点（包含根的所有非终止后代）"""
    out: List['MCTSNode'] = []
    def dfs(n: 'MCTSNode'):
        if n is None:
            return
        if not n.is_terminal:
            out.append(n)
        for _a, ch in (n.children.items() if n.children else []):
            dfs(ch)
    dfs(root)
    return out

def _depth_of(node: 'MCTSNode') -> int:
    """返回节点深度，优先使用stats.depth，否则回溯父链计数"""
    d = getattr(node, "stats", None)
    if d is not None and hasattr(d, "depth"):
        return d.depth
    depth = 0
    cur = node
    while cur and cur.parent:
        depth += 1
        cur = cur.parent
    return depth

def select_global_best_node(
    root: 'MCTSNode',
    lambda1: float = 1.0,
    lambda2: float = 0.0,
    lambda3: float = 0.0,
    lambda4: float = 0.0,
    depth_bonus_type: str = "constant",  # constant | log | sqrt
    involve_uncertainty_bonus: bool = True,
    max_depth: _Optional[int] = None,
    force_to_frontier: bool = False,
    get_expansion_width_at_depth: _Optional[Callable[[int], int]] = None,
) -> 'MCTSNode':
    """
    模仿 DeepSearch 的全局选择：从整棵树的非终止节点里选一个前沿节点
    打分 = 质量潜力 + 不确定性奖励 + 深度奖励
    质量潜力 = λ1*tanh(Q_parent) + λ4*tanh(Q_node)
    不确定性奖励 ≈ λ2 * token-level entropy（这里用 action_entropy/stat.expansion_entropy 近似）
    深度奖励 = λ3 * f(depth)
    """
    all_nodes = _collect_non_terminal_nodes(root)
    if force_to_frontier and get_expansion_width_at_depth is not None:
        filtered = []
        for n in all_nodes:
            dep = _depth_of(n)
            width = get_expansion_width_at_depth(dep)
            if len(n.children) < width:
                filtered.append(n)
        all_nodes = filtered
    best_score = -float("inf")
    best_node: 'MCTSNode' = None
    for node in all_nodes:
        if node.parent is None:
            continue
        parent_q = node.parent.q_value
        node_q = node.q_value
        quality_potential = lambda1 * math.tanh(parent_q)
        if lambda4 > 0:
            quality_potential += lambda4 * math.tanh(node_q)
        uncertainty_bonus = 0.0
        if involve_uncertainty_bonus:
            ent = node.action_entropy if hasattr(node, "action_entropy") else 0.0
            if ent == 0.0 and hasattr(getattr(node, "stats", None), "expansion_entropy"):
                ent = node.stats.expansion_entropy
            uncertainty_bonus = lambda2 * ent
        dep = _depth_of(node)
        if depth_bonus_type == "constant":
            depth_bonus = lambda3 * dep
        elif depth_bonus_type == "log":
            depth_bonus = lambda3 * math.log(dep + 1)
        elif depth_bonus_type == "sqrt":
            md = max_depth if max_depth is not None else (dep if dep > 0 else 1)
            depth_bonus = lambda3 * math.sqrt(dep / md)
        else:
            depth_bonus = 0.0
        score = quality_potential + uncertainty_bonus + depth_bonus
        if score > best_score:
            best_score = score
            best_node = node
    return best_node
