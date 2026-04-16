#!/usr/bin/env python3
"""
简单验证 vLLM 的 prompt_logprobs 功能
"""

import torch
try:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    print("[✓] Imports successful")
except ImportError as e:
    print(f"[✗] Import error: {e}")
    exit(1)

# 使用 Qwen2.5-3B-Instruct 模型
model_name = "Qwen/Qwen2.5-3B-Instruct"

print(f"[*] Loading model: {model_name}")
tokenizer = AutoTokenizer.from_pretrained(model_name)

llm = LLM(
    model=model_name,
    gpu_memory_utilization=0.5,
    max_model_len=4096,
)
print("[+] Model loaded")

# 测试数据
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
response = "The answer is 4."

print(f"\n[*] Prompt: {prompt[:80]}...")
print(f"[*] Response: {response}")

# 方法1: 使用 prompt_logprobs
full_prompt = prompt + response

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=1,
    prompt_logprobs=5,  # top-5 logprobs for each position
)

outputs = llm.generate([full_prompt], sampling_params=sampling_params)
output = outputs[0]

print(f"\n[*] Output type: {type(output)}")
print(f"[*] Has prompt_logprobs: {hasattr(output, 'prompt_logprobs')}")

prompt_logprobs = getattr(output, 'prompt_logprobs', None)
if prompt_logprobs:
    print(f"[*] prompt_logprobs length: {len(prompt_logprobs)}")
    print(f"\n[*] First 5 entries:")
    for i, p in enumerate(prompt_logprobs[:5]):
        print(f"  pos {i}: {type(p).__name__} = {p}")

    # 解析 response 的概率
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = tokenizer.encode(response, add_special_tokens=False)

    print(f"\n[*] Prompt tokens: {len(prompt_tokens)}")
    print(f"[*] Response tokens: {response_tokens}")

    # 注意：vLLM 的 prompt_logprobs 通常第一个位置是 None
    offset = 1 if prompt_logprobs[0] is None else 0
    print(f"[*] Offset: {offset}")

    response_start_idx = len(prompt_tokens)
    print(f"[*] Response starts at index: {response_start_idx + offset}")

    # 计算 response 的 log prob
    total_logprob = 0.0
    matched = 0

    for i, token_id in enumerate(response_tokens):
        pos = response_start_idx + i + offset
        if pos >= len(prompt_logprobs):
            print(f"[!] Position {pos} out of range")
            break

        token_logprobs = prompt_logprobs[pos]
        if token_logprobs is None:
            print(f"[!] No logprobs at position {pos}")
            continue

        # 转换为字典
        if isinstance(token_logprobs, dict):
            logprob_dict = token_logprobs
        else:
            logprob_dict = dict(token_logprobs)

        if token_id in logprob_dict:
            lp = logprob_dict[token_id]
            total_logprob += lp
            matched += 1
            print(f"  Token {i} (id={token_id}): logprob={lp:.4f}")
        else:
            # 显示可用的 token
            available = list(logprob_dict.keys())[:3]
            print(f"  Token {i} (id={token_id}): NOT in top-5. Available: {available}")

    print(f"\n[✓] Matched tokens: {matched}/{len(response_tokens)}")
    print(f"[✓] Total logprob: {total_logprob:.4f}")
    if matched > 0:
        print(f"[✓] Average logprob: {total_logprob/matched:.4f}")

# 清理
del llm
torch.cuda.empty_cache()
print("\n[+] Test completed")
