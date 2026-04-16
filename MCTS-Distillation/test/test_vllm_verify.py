#!/usr/bin/env python3
"""
验证 vLLM compute_logprob 的正确性
"""

import torch
import math
try:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    print("[✓] Imports successful\n")
except ImportError as e:
    print(f"[✗] Import error: {e}")
    exit(1)

# 使用 Qwen2.5-3B-Instruct
model_name = "/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"
print(f"[*] Loading {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = LLM(model=model_name, gpu_memory_utilization=0.5, max_model_len=4096)
print("[+] Model loaded\n")

# 测试场景：简单的问答
messages = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "2+2=?"},
]

# 构建 prompt
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print(f"[*] Prompt: {prompt!r}")
print(f"[*] Prompt tokens: {tokenizer.encode(prompt, add_special_tokens=False)}\n")

# 我们要计算概率的 response
response = "4"
print(f"[*] Target response: {response!r}")
print(f"[*] Response tokens: {tokenizer.encode(response, add_special_tokens=False)}\n")

# ============================================================================
# 方法1：使用 generate 生成并获取 logprobs（baseline）
# ============================================================================
print("="*60)
print("Method 1: Direct generation (baseline)")
print("="*60)

sampling_params_gen = SamplingParams(
    temperature=0.0,
    max_tokens=10,
    logprobs=5,  # 获取生成的 logprobs
)

outputs_gen = llm.generate([prompt], sampling_params=sampling_params_gen)
output_gen = outputs_gen[0].outputs[0]

generated_text = output_gen.text
print(f"[*] Generated: {generated_text!r}")
print(f"[*] Cumulative logprob: {output_gen.cumulative_logprob}")
print(f"[*] Token IDs: {output_gen.token_ids}")

if hasattr(output_gen, 'logprobs') and output_gen.logprobs:
    print(f"[*] Logprobs per position:")
    for i, (token_id, logprob_dict) in enumerate(zip(output_gen.token_ids, output_gen.logprobs)):
        if token_id in logprob_dict:
            print(f"  pos {i} (id={token_id}): {logprob_dict[token_id]:.4f}")
        else:
            print(f"  pos {i} (id={token_id}): not in top-5")

# ============================================================================
# 方法2：使用 prompt_logprobs 计算给定 response 的概率
# ============================================================================
print("\n" + "="*60)
print("Method 2: Using prompt_logprobs")
print("="*60)

full_prompt = prompt + response
print(f"[*] Full prompt: {full_prompt!r}")

sampling_params_prompt = SamplingParams(
    temperature=0.0,
    max_tokens=1,
    prompt_logprobs=10,
)

outputs_prompt = llm.generate([full_prompt], sampling_params=sampling_params_prompt)
output_prompt = outputs_prompt[0]

prompt_logprobs = getattr(output_prompt, 'prompt_logprobs', None)
print(f"[*] Has prompt_logprobs: {prompt_logprobs is not None}")

if prompt_logprobs:
    print(f"[*] prompt_logprobs length: {len(prompt_logprobs)}")

    # 检查结构
    print(f"\n[*] Structure check:")
    for i in range(min(5, len(prompt_logprobs))):
        p = prompt_logprobs[i]
        if p is None:
            print(f"  pos {i}: None")
        elif isinstance(p, dict):
            print(f"  pos {i}: dict with {len(p)} entries")
        else:
            print(f"  pos {i}: {type(p)} = {p}")

    # 计算 response 部分的 logprob
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    response_tokens = tokenizer.encode(response, add_special_tokens=False)

    print(f"\n[*] Prompt has {len(prompt_tokens)} tokens")
    print(f"[*] Response has {len(response_tokens)} tokens: {response_tokens}")

    # vLLM 的 prompt_logprobs 行为：
    # - 第一个元素对应第一个 token 的概率（通常是 None，因为没有前置 token）
    # - 第 i 个元素对应第 i 个 token 的概率（基于 0..i-1）
    # 所以 prompt_logprobs[i] 对应 full_prompt_tokens[i-1] 的概率

    full_tokens = tokenizer.encode(full_prompt, add_special_tokens=False)
    print(f"[*] Full prompt has {len(full_tokens)} tokens: {full_tokens}")

    # 找到 response 开始的位置
    # 方法：在 full_tokens 中找到 response_tokens
    response_start = -1
    for i in range(len(full_tokens) - len(response_tokens) + 1):
        if full_tokens[i:i+len(response_tokens)] == response_tokens:
            response_start = i
            break

    print(f"[*] Response starts at token position: {response_start}")

    if response_start >= 0:
        # prompt_logprobs 的索引
        # prompt_logprobs[i] 对应 full_tokens[i] 的概率
        # 但通常 prompt_logprobs[0] = None（第一个 token 没有前置）
        # 所以 prompt_logprobs[i] 对应 full_tokens[i-1] 当 i > 0

        total_logprob = 0.0
        matched = 0

        for i, resp_token in enumerate(response_tokens):
            # full_tokens 中的位置
            full_pos = response_start + i
            # prompt_logprobs 中的位置（需要考虑偏移）
            logprob_pos = full_pos + 1  # +1 因为 prompt_logprobs[0] 是 None

            if logprob_pos >= len(prompt_logprobs):
                print(f"[!] Position {logprob_pos} out of range")
                break

            token_logprobs = prompt_logprobs[logprob_pos]
            if token_logprobs is None:
                print(f"[!] No logprobs at position {logprob_pos}")
                continue

            # 转换为字典
            logprob_dict = dict(token_logprobs) if not isinstance(token_logprobs, dict) else token_logprobs

            if resp_token in logprob_dict:
                lp = logprob_dict[resp_token]
                total_logprob += lp
                matched += 1
                prob = math.exp(lp)
                print(f"  [✓] Response token {i} (id={resp_token}): logprob={lp:.4f}, prob={prob:.4f}")
            else:
                available = list(logprob_dict.keys())[:5]
                print(f"  [✗] Response token {i} (id={resp_token}): NOT in top-10. Available: {available}")

        print(f"\n[*] Matched: {matched}/{len(response_tokens)}")
        print(f"[*] Total logprob: {total_logprob:.4f}")
        if matched > 0:
            print(f"[*] Average logprob: {total_logprob/matched:.4f}")
            print(f"[*] Perplexity: {math.exp(-total_logprob/matched):.4f}")

# ============================================================================
# 清理
# ============================================================================
del llm
torch.cuda.empty_cache()
print("\n[+] Test completed")
