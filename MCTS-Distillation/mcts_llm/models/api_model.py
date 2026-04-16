"""
API模型实现
支持OpenAI API、Anthropic API等
模型只生成字符串，不负责动作解析
"""

import time
import os
from typing import List, Dict, Optional, Any

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from .base import BaseLLMModel, LLMGenerationResult


class APILLMModel(BaseLLMModel):
    """
    API模型实现

    支持OpenAI、Anthropic等API提供商
    只负责生成字符串，动作解析由环境负责
    """

    def __init__(
        self,
        model_name_or_path: str,
        api_type: str = "openai",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        timeout: int = 60,
        **kwargs
    ):
        super().__init__(model_name_or_path, **kwargs)
        self.api_type = api_type.lower()
        self.api_key = api_key or self._get_api_key(api_type)
        self.api_base = api_base
        self.timeout = timeout

        self.client = None

    def _get_api_key(self, api_type: str) -> str:
        """从环境变量获取API密钥"""
        if api_type == "openai":
            return os.environ.get("OPENAI_API_KEY", "")
        elif api_type == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY", "")
        return ""

    def initialize(self) -> bool:
        """初始化API客户端"""
        if self.api_type == "openai":
            if not OPENAI_AVAILABLE:
                print("[APILLMModel] openai package not available, please install: pip install openai")
                return False
            if not self.api_key:
                print("[APILLMModel] OPENAI_API_KEY not set")
                return False

            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
            )

        elif self.api_type == "anthropic":
            if not ANTHROPIC_AVAILABLE:
                print("[APILLMModel] anthropic package not available, please install: pip install anthropic")
                return False
            if not self.api_key:
                print("[APILLMModel] ANTHROPIC_API_KEY not set")
                return False

            self.client = anthropic.Anthropic(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
            )

        else:
            print(f"[APILLMModel] Unsupported API type: {self.api_type}")
            return False

        self._initialized = True
        print(f"[APILLMModel] Initialized with {self.api_type} API")
        return True

    def _convert_messages_for_api(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """转换消息格式为API格式"""
        if self.api_type == "anthropic":
            # Anthropic使用不同的role名称
            converted = []
            for msg in messages:
                role = msg["role"]
                if role == "system":
                    # Anthropic的system message在create时单独传入
                    continue
                converted.append({
                    "role": role,
                    "content": msg["content"]
                })
            return converted
        return messages

    def _extract_system_message(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """提取system消息"""
        for msg in messages:
            if msg["role"] == "system":
                return msg["content"]
        return None

    def _print_request_time(self, start_time: float, attempt: int):
        elapsed = time.time() - start_time
        print(f"[APILLMModel] {self.api_type} request attempt {attempt + 1} took {elapsed:.2f}s")

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 100,
        **kwargs
    ) -> LLMGenerationResult:
        """
        生成单个回复

        Args:
            messages: 对话历史
            temperature: 采样温度
            top_p: nucleus sampling参数
            max_tokens: 最大生成token数

        Returns:
            LLMGenerationResult，包含生成的原始文本字符串
        """
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")

        max_try = 3
        attempt = 0
        if self.api_type == "openai":
            while attempt < max_try:
                start_time = time.time()
                response = self.client.chat.completions.create(
                    model=self.model_name_or_path,
                    messages=messages,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                self._print_request_time(start_time, attempt)
                content = response.choices[0].message.content
                if content is not None and content.strip():
                    text = content.strip()
                    return LLMGenerationResult(
                        text=text,
                        log_prob=0.0,
                        metadata={
                            "finish_reason": response.choices[0].finish_reason,
                        }
                    )
                attempt += 1
            return LLMGenerationResult(
                text="",
                log_prob=0.0,
                metadata={
                    "finish_reason": "empty_response",
                }
            )

        elif self.api_type == "anthropic":
            system_msg = self._extract_system_message(messages)
            chat_messages = self._convert_messages_for_api(messages)

            while attempt < max_try:
                start_time = time.time()
                response = self.client.messages.create(
                    model=self.model_name_or_path,
                    messages=chat_messages,
                    system=system_msg,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                self._print_request_time(start_time, attempt)
                content = response.content[0].text if response.content else None
                if content is not None and content.strip():
                    text = content.strip()
                    return LLMGenerationResult(
                        text=text,
                        log_prob=0.0,
                        metadata={
                            "stop_reason": response.stop_reason,
                        }
                    )
                attempt += 1
            return LLMGenerationResult(
                text="",
                log_prob=0.0,
                metadata={
                    "stop_reason": "empty_response",
                }
            )

        else:
            raise ValueError(f"Unsupported API type: {self.api_type}")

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

        Returns:
            LLMGenerationResult列表
        """
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")

        results = []
        max_try = 3

        # API (如OpenRouter) 通常不支持 n 参数，使用并发请求
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _generate_one():
            """生成单个结果"""
            for _ in range(max_try):
                result = self.generate(messages, temperature, top_p, max_tokens)
                if result.text:  # 如果成功生成
                    return result
            return LLMGenerationResult(text="", log_prob=0.0, metadata={"error": "failed"})

        # 并发请求 n 次
        with ThreadPoolExecutor(max_workers=min(n, 10)) as executor:
            futures = [executor.submit(_generate_one) for _ in range(n)]
            for future in as_completed(futures):
                result = future.result()
                if result.text:
                    results.append(result)

        return results

        return results

    def compute_logprob(
        self,
        messages: List[Dict[str, str]],
        response: str,
    ) -> Dict[str, Any]:
        """
        计算给定 response 的 log probability 和熵

        对于 API 模型，尝试使用 API 的 logprobs 功能（如果支持）。
        如果不支持，则返回默认值。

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
        if not self._initialized:
            raise RuntimeError("Model not initialized. Call initialize() first.")

        # API 模型默认返回高先验（因为是 SFT 动作）
        # 如果 API 支持 logprobs，可以在这里实现
        # 目前返回默认值
        return {
            "log_prob": 0.0,
            "log_prob_sum": 0.0,
            "entropy": 0.0,
            "n_tokens": len(response.split()),  # 粗略估计
            "length_normalized_prior": 0.8,  # SFT 动作的默认高先验
        }

    def close(self):
        """释放资源"""
        self.client = None
        self._initialized = False
