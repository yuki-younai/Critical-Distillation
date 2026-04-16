"""
vLLM模型实现
基于vLLM的高效推理
模型只生成字符串，不负责动作解析
"""

import torch
import time
import math
from typing import List, Dict, Optional, Any

try:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False

from .base import BaseLLMModel, LLMGenerationResult


class VLLMModel(BaseLLMModel):
    """
    vLLM模型实现

    基于vLLM的高效批量推理，支持多卡并行
    只负责生成字符串，动作解析由环境负责
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: int = 0,
        gpu_memory_utilization: float = 0.8,
        tensor_parallel_size: int = 1,
        max_model_len: int = 8192,
        dtype: str = "bfloat16",
        **kwargs
    ):
        super().__init__(model_name_or_path, **kwargs)
        self.device = device
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len
        self.dtype = dtype

        self.llm = None
        self.tokenizer = None
        self.config = None
        # 用于 compute_logprob 的 transformers 模型
        self._transformers_model = None

    def initialize(self) -> bool:
        """初始化vLLM模型"""
        if not VLLM_AVAILABLE:
            print("[VLLMModel] vLLM not available, please install: pip install vllm")
            return False

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)

            self.config = AutoConfig.from_pretrained(self.model_name_or_path)
            model_max_len = getattr(self.config, 'max_position_embeddings', None)
            if model_max_len is not None:
                self.max_model_len = min(model_max_len, self.max_model_len)

            gpu_count = torch.cuda.device_count()
            if gpu_count > 1 and self.tensor_parallel_size == 1:
                self.tensor_parallel_size = gpu_count

            self.llm = LLM(
                model=self.model_name_or_path,
                gpu_memory_utilization=self.gpu_memory_utilization,
                tensor_parallel_size=self.tensor_parallel_size,
                max_model_len=self.max_model_len,
                enable_prefix_caching=True,
                dtype=self.dtype,
            )

            torch.cuda.empty_cache()
            self._initialized = True
            print(f"[VLLMModel] Initialized successfully with {self.tensor_parallel_size} GPUs")
            return True

        except Exception as e:
            print(f"[VLLMModel] Initialization failed: {e}")
            return False

    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        将messages格式转换为prompt字符串

        Args:
            messages: 对话历史 [{"role": "...", "content": "..."}, ...]

        Returns:
            格式化后的prompt字符串
        """
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return prompt

    def _get_transformers_model(self):
        """懒加载 transformers 模型用于 compute_logprob"""
        if self._transformers_model is None:
            print("[VLLMModel] Loading transformers model for logprob computation...")
            self._transformers_model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype=torch.bfloat16 if self.dtype == "bfloat16" else torch.float16,
                device_map="auto",
            )
            self._transformers_model.eval()
            print("[VLLMModel] Transformers model loaded")
        return self._transformers_model

    def compute_logprob(
        self,
        messages: List[Dict[str, str]],
        response: str,
    ) -> Dict[str, Any]:
        """
        计算给定 response 的 log probability 和熵

        使用 Transformers 库进行前向传播，计算给定 response 的生成概率。
        这是计算 SFT 轨迹概率的正确方法。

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

        try:
            model = self._get_transformers_model()

            # 构建 prompt
            prompt = self._build_prompt(messages)

            # 编码 prompt 和 response
            prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
            response_tokens = self.tokenizer.encode(response, add_special_tokens=False, return_tensors="pt")

            # 完整输入
            full_input = torch.cat([prompt_tokens, response_tokens], dim=1).to(model.device)

            with torch.no_grad():
                outputs = model(full_input)
                logits = outputs.logits

            # 计算 response 每个 token 的 logprob
            # logits[i] 是预测第 i+1 个 token 的 logits
            # 所以我们需要 logits[prompt_len-1 : prompt_len+response_len-1] 来预测 response tokens
            prompt_len = prompt_tokens.shape[1]
            response_len = response_tokens.shape[1]

            log_probs = []
            entropies = []

            for i in range(response_len):
                # 当前位置在 full_input 中的索引
                pos = prompt_len + i - 1  # -1 because logits[i] predicts token i+1
                if pos < 0:
                    continue

                # 获取该位置的 logits
                pos_logits = logits[0, pos, :]  # [vocab_size]

                # 计算概率分布
                probs = torch.softmax(pos_logits, dim=-1)

                # 获取目标 token 的概率
                target_token = response_tokens[0, i].item()
                token_prob = probs[target_token].item()
                token_log_prob = math.log(token_prob) if token_prob > 0 else -float('inf')
                log_probs.append(token_log_prob)

                # 计算熵: H = -sum(p * log(p))
                entropy = -torch.sum(probs * torch.log(probs + 1e-10)).item()
                entropies.append(entropy)

            if len(log_probs) == 0:
                return {
                    "log_prob": 0.0,
                    "log_prob_sum": 0.0,
                    "entropy": 0.0,
                    "n_tokens": response_len,
                    "length_normalized_prior": 0.8,
                }

            # 计算统计值
            log_prob_sum = sum(log_probs)
            avg_log_prob = log_prob_sum / len(log_probs)
            avg_entropy = sum(entropies) / len(entropies) if entropies else 0.0

            # 计算长度正则化先验（模仿 MCTS-DPO）
            length_penalty = 1.25
            denominator = len(log_probs) ** length_penalty
            length_normalized_log_p = log_prob_sum / denominator
            length_normalized_prior = math.exp(length_normalized_log_p)

            return {
                "log_prob": avg_log_prob,
                "log_prob_sum": log_prob_sum,
                "entropy": avg_entropy,
                "n_tokens": len(log_probs),
                "length_normalized_prior": length_normalized_prior,
            }

        except Exception as e:
            print(f"[VLLMModel] Warning: Error in compute_logprob: {e}")
            import traceback
            traceback.print_exc()
            # 返回默认值
            return {
                "log_prob": 0.0,
                "log_prob_sum": 0.0,
                "entropy": 0.0,
                "n_tokens": len(response.split()),
                "length_normalized_prior": 0.8,
            }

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

        prompt = self._build_prompt(messages)

        sampling_params = SamplingParams(
            n=1,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=int(time.time_ns()) % (2**32),
            logprobs=1,  # 启用logprobs返回，记录选中token的logprob
        )

        outputs = self.llm.generate([prompt], sampling_params=sampling_params)

        # 解析结果
        output = outputs[0].outputs[0]
        text = output.text.strip()

        # 计算序列统计信息（包括log_p、熵、长度正则化先验）
        seq_stats = self._compute_sequence_stats(output)

        # 使用平均log_p作为log_prob（向后兼容）
        avg_logprob = seq_stats["avg_log_p"]

        return LLMGenerationResult(
            text=text,
            log_prob=avg_logprob,
            tokens=None,  # vLLM默认不返回token字符串列表
            metadata={
                "prompt_length": len(prompt),
                "finish_reason": output.finish_reason,
                # 详细的概率和熵统计
                "log_p_sum": seq_stats["log_p_sum"],
                "avg_log_p": seq_stats["avg_log_p"],
                "entropy": seq_stats["entropy"],
                "length_normalized_log_p": seq_stats["length_normalized_log_p"],
                "length_normalized_prior": seq_stats["length_normalized_prior"],
                "n_tokens": seq_stats["n_tokens"],
            }
        )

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

        prompt = self._build_prompt(messages)

        sampling_params = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=int(time.time_ns()) % (2**32),
            logprobs=1,  # 启用logprobs返回
        )

        outputs = self.llm.generate([prompt], sampling_params=sampling_params)

        # 解析结果
        results = []
        for output in outputs[0].outputs:
            text = output.text.strip()

            # 计算序列统计信息（包括log_p、熵、长度正则化先验）
            seq_stats = self._compute_sequence_stats(output)
            avg_logprob = seq_stats["avg_log_p"]

            results.append(LLMGenerationResult(
                text=text,
                log_prob=avg_logprob,
                metadata={
                    "finish_reason": output.finish_reason,
                    # 详细的概率和熵统计
                    "log_p_sum": seq_stats["log_p_sum"],
                    "avg_log_p": seq_stats["avg_log_p"],
                    "entropy": seq_stats["entropy"],
                    "length_normalized_log_p": seq_stats["length_normalized_log_p"],
                    "length_normalized_prior": seq_stats["length_normalized_prior"],
                    "n_tokens": seq_stats["n_tokens"],
                }
            ))

        return results

    def _compute_sequence_stats(self, output, length_penalty: float = 1.25) -> Dict[str, float]:
        """
        计算序列的完整统计信息，包括log_p、熵和长度正则化先验

        模仿MCTS-DPO的计算方法:
        - log_p_sum: 所有token log概率之和 (cumulative_logprob)
        - avg_log_p: 平均token log概率
        - entropy: 基于token分布的平均熵
        - length_normalized_log_p: 长度正则化的log概率
        - length_normalized_prior: 长度正则化的先验概率 (exp of normalized log_p)

        Args:
            output: vLLM的CompletionOutput对象
            length_penalty: 长度惩罚系数，默认1.25（来自MCTS-DPO）

        Returns:
            包含各种统计量的字典
        """
        stats = {
            "log_p_sum": 0.0,
            "avg_log_p": 0.0,
            "entropy": 0.0,
            "length_normalized_log_p": 0.0,
            "length_normalized_prior": 1.0,
            "n_tokens": 0,
        }

        if not hasattr(output, 'token_ids') or not output.token_ids:
            return stats

        n_tokens = len(output.token_ids)
        stats["n_tokens"] = n_tokens

        # 1. 计算log_p_sum和avg_log_p
        if hasattr(output, 'cumulative_logprob') and output.cumulative_logprob is not None:
            log_p_sum = output.cumulative_logprob
        elif hasattr(output, 'logprobs') and output.logprobs is not None:
            # 从logprobs列表计算
            logprobs_list = output.logprobs
            log_p_sum = 0.0
            for token_logprobs in logprobs_list:
                if token_logprobs:
                    # vLLM 可能返回 Logprob 对象
                    max_logprob = max(lp.logprob if hasattr(lp, 'logprob') else float(lp) for lp in token_logprobs.values())
                    log_p_sum += max_logprob
        else:
            log_p_sum = 0.0

        stats["log_p_sum"] = log_p_sum
        stats["avg_log_p"] = log_p_sum / n_tokens if n_tokens > 0 else 0.0

        # 2. 计算熵（基于每个位置的top-k分布）
        entropy_sum = 0.0
        if hasattr(output, 'logprobs') and output.logprobs is not None:
            for token_logprobs in output.logprobs:
                if token_logprobs:
                    # 将logprobs转换为概率
                    logprobs_values = [lp.logprob if hasattr(lp, 'logprob') else float(lp) for lp in token_logprobs.values()]
                    # 使用log-sum-exp技巧避免数值溢出
                    max_logprob = max(logprobs_values)
                    exp_logprobs = [math.exp(lp - max_logprob) for lp in logprobs_values]
                    sum_exp = sum(exp_logprobs)
                    probs = [e / sum_exp for e in exp_logprobs]

                    # 计算该位置的熵: H = -sum(p * log(p))
                    token_entropy = 0.0
                    for p in probs:
                        if p > 1e-10:
                            token_entropy -= p * math.log(p)
                    entropy_sum += token_entropy

        stats["entropy"] = entropy_sum / n_tokens if n_tokens > 0 else 0.0

        # 3. 计算长度正则化的先验（模仿MCTS-DPO）
        # 公式: prior = exp(log_p_sum / (n_tokens ^ length_penalty))
        if n_tokens > 0 and length_penalty >= 0:
            # 分母是 n_tokens ^ length_penalty
            denominator = n_tokens ** length_penalty
            length_normalized_log_p = log_p_sum / denominator
            stats["length_normalized_log_p"] = length_normalized_log_p
            stats["length_normalized_prior"] = math.exp(length_normalized_log_p)

        return stats

    def close(self):
        """释放资源"""
        if self.llm is not None:
            del self.llm
        if self._transformers_model is not None:
            del self._transformers_model
        torch.cuda.empty_cache()
        self._initialized = False
