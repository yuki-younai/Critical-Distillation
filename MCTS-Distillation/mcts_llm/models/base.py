"""
LLM模型基类
定义统一的模型接口
模型只负责生成字符串，动作解析由环境负责
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Optional, Any
import math


@dataclass
class LLMGenerationResult:
    """
    LLM生成结果

    包含生成的文本字符串，以及概率、熵等元信息
    动作解析由环境负责
    """
    text: str                      # 生成的原始文本
    log_prob: float = 0.0          # 生成的对数概率
    tokens: Optional[List[str]] = None  # 生成的token列表（可选）
    metadata: Dict[str, Any] = None     # 额外元数据

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseLLMModel(ABC):
    """
    LLM模型基类

    所有具体的模型实现（vLLM、API等）都需要继承此类
    模型只负责生成字符串，不负责动作解析
    动作解析由环境（env.parse_action）负责
    """

    def __init__(self, model_name_or_path: str, **kwargs):
        """
        初始化模型

        Args:
            model_name_or_path: 模型名称或路径
            **kwargs: 额外的模型特定参数
        """
        self.model_name_or_path = model_name_or_path
        self.kwargs = kwargs
        self._initialized = False

    @abstractmethod
    def initialize(self) -> bool:
        """
        初始化模型资源

        Returns:
            是否初始化成功
        """
        pass

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 100,
        **kwargs
    ) -> LLMGenerationResult:
        """
        生成回复

        Args:
            messages: 对话历史，格式为 [{"role": "system/user/assistant", "content": "..."}, ...]
            temperature: 采样温度
            top_p: nucleus sampling参数
            max_tokens: 最大生成token数
            **kwargs: 额外参数

        Returns:
            LLMGenerationResult，包含生成的文本字符串
            注意：模型不负责解析动作，只返回原始文本
        """
        pass

    @abstractmethod
    def generate_multiple(
        self,
        messages: List[Dict[str, str]],
        n: int = 5,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 100,
        **kwargs
    ) -> List[LLMGenerationResult]:
        """
        生成多个候选回复

        Args:
            messages: 对话历史
            n: 生成数量
            temperature: 采样温度
            top_p: nucleus sampling参数
            max_tokens: 最大生成token数
            **kwargs: 额外参数

        Returns:
            LLMGenerationResult列表，每个包含生成的文本字符串
        """
        pass

    @abstractmethod
    def compute_logprob(
        self,
        messages: List[Dict[str, str]],
        response: str,
    ) -> Dict[str, Any]:
        """
        计算给定 response 的 log probability 和熵

        使用模型的前向传播计算给定 response 的生成概率，
        而不是重新生成。这是 SFT 轨迹计算的关键方法。

        Args:
            messages: 对话历史（作为 context）
            response: 给定的 response（SFT 动作）

        Returns:
            Dict 包含:
            - log_prob: 平均 token log probability
            - log_prob_sum: 总 log probability
            - entropy: 平均熵（基于每个位置的概率分布）
            - n_tokens: token 数量
            - length_normalized_prior: 长度正则化先验
        """
        pass

    def close(self):
        """释放模型资源"""
        self._initialized = False

    def _compute_entropy(self, probabilities: List[float]) -> float:
        """
        计算概率分布的熵

        Args:
            probabilities: 概率分布

        Returns:
            熵值
        """
        entropy = 0.0
        for p in probabilities:
            if p > 1e-10:  # 避免log(0)
                entropy -= p * math.log(p)
        return entropy
