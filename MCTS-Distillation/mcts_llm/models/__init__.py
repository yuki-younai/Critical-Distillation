"""
模型接口模块
提供统一的LLM调用接口，支持vLLM和API模型
模型只负责生成字符串，动作解析由环境负责
"""

from .base import BaseLLMModel, LLMGenerationResult
from .vllm_model import VLLMModel
from .api_model import APILLMModel

__all__ = [
    "BaseLLMModel",
    "LLMGenerationResult",
    "VLLMModel",
    "APILLMModel",
]
