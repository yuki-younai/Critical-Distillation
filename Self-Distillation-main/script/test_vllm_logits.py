
from vllm import LLM, SamplingParams
import torch

def test_vllm_full_logprobs():
    model_path = "/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"
    
    print(f"Loading model from {model_path}...")
    # 尝试设置 max_logprobs
    try:
        llm = LLM(model=model_path, tensor_parallel_size=1, gpu_memory_utilization=0.5, max_logprobs=152000)
    except TypeError:
        print("max_logprobs not supported in LLM constructor, trying default")
        llm = LLM(model=model_path, tensor_parallel_size=1, gpu_memory_utilization=0.5)

    # 获取 vocab size
    vocab_size = llm.llm_engine.model_config.hf_config.vocab_size
    print(f"Vocab size: {vocab_size}")
    
    prompts = ["Hello, my name is"]
    
    # 尝试请求全 Logprobs
    # 注意：vLLM 可能限制 logprobs 的最大值
    try:
        print("Attempting to request full logprobs...")
        sampling_params = SamplingParams(temperature=0, max_tokens=1, logprobs=vocab_size)
        outputs = llm.generate(prompts, sampling_params)
        
        logprobs = outputs[0].outputs[0].logprobs[0]
        print(f"Successfully got {len(logprobs)} logprobs for the first token.")
        
    except Exception as e:
        print(f"Failed to get full logprobs: {e}")

if __name__ == "__main__":
    test_vllm_full_logprobs()
