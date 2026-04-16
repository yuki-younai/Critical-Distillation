#!/usr/bin/env python3
"""
详细测试 vLLM prompt_logprobs 的结构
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

model_name = "/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"
print(f"[*] Loading {model_name}...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = LLM(model=model_name, gpu_memory_utilization=0.5, max_model_len=4096)
print("[+] Model loaded\n")

# 简单测试
prompt_text = "2+2="
response_text = "4"
full_text = prompt_text + response_text

print("="*60)
print("Test: Simple text")
print("="*60)
print(f"[*] Prompt: {prompt_text!r}")
print(f"[*] Response: {response_text!r}")
print(f"[*] Full: {full_text!r}")

prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
response_tokens = tokenizer.encode(response_text, add_special_tokens=False)
full_tokens = tokenizer.encode(full_text, add_special_tokens=False)

print(f"\n[*] Prompt tokens ({len(prompt_tokens)}): {prompt_tokens}")
print(f"[*] Response tokens ({len(response_tokens)}): {response_tokens}")
print(f"[*] Full tokens ({len(full_tokens)}): {full_tokens}")

# 使用 prompt_logprobs
sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=1,
    prompt_logprobs=5,
)

outputs = llm.generate([full_text], sampling_params=sampling_params)
output = outputs[0]
prompt_logprobs = getattr(output, 'prompt_logprobs', None)

print(f"\n[*] prompt_logprobs length: {len(prompt_logprobs)}")
print(f"[*] prompt_logprobs structure:")
for i, p in enumerate(prompt_logprobs):
    if p is None:
        print(f"  [{i:2d}] None")
    elif isinstance(p, dict):
        # 显示每个位置的实际 token 和其概率
        if i > 0 and i-1 < len(full_tokens):
            actual_token = full_tokens[i-1]
            if actual_token in p:
                lp = p[actual_token]
                lp_val = lp.logprob if hasattr(lp, 'logprob') else float(lp)
                print(f"  [{i:2d}] token_id={actual_token:6d}, logprob={lp_val:8.4f}")
            else:
                print(f"  [{i:2d}] token_id={actual_token:6d}, NOT in top-5")
        else:
            print(f"  [{i:2d}] dict with {len(p)} entries")
    else:
        print(f"  [{i:2d}] {type(p)}: {p}")

# 现在测试复杂情况：带 chat template 的
print("\n" + "="*60)
print("Test: With chat template")
print("="*60)

messages = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "2+2=?"},
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
response = "4"
full_prompt = prompt + response

print(f"[*] Prompt: {prompt!r}")
print(f"[*] Response: {response!r}")

prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
response_tokens = tokenizer.encode(response, add_special_tokens=False)
full_tokens = tokenizer.encode(full_prompt, add_special_tokens=False)

print(f"\n[*] Prompt tokens ({len(prompt_tokens)}): {prompt_tokens}")
print(f"[*] Response tokens ({len(response_tokens)}): {response_tokens}")
print(f"[*] Full tokens ({len(full_tokens)}): {full_tokens}")

outputs = llm.generate([full_prompt], sampling_params=sampling_params)
output = outputs[0]
prompt_logprobs = getattr(output, 'prompt_logprobs', None)

print(f"\n[*] prompt_logprobs length: {len(prompt_logprobs)}")

# 找到 response 开始的位置
# 方法：在 full_tokens 中找 response_tokens 的序列
response_start = -1
for i in range(len(full_tokens) - len(response_tokens) + 1):
    if full_tokens[i:i+len(response_tokens)] == response_tokens:
        response_start = i
        break

print(f"[*] Response starts at token index: {response_start}")

if response_start >= 0:
    print(f"\n[*] Computing logprob for response tokens:")
    total_logprob = 0.0
    matched = 0

    for i, resp_token in enumerate(response_tokens):
        # full_tokens 中的位置
        full_pos = response_start + i
        # prompt_logprobs 的索引
        # prompt_logprobs[i] 对应 full_tokens[i-1] (对于 i > 0)
        # 所以 prompt_logprobs[full_pos + 1] 对应 full_tokens[full_pos]
        logprob_idx = full_pos + 1

        if logprob_idx >= len(prompt_logprobs):
            print(f"  Token {i} (id={resp_token}): logprob_idx {logprob_idx} out of range")
            continue

        token_logprobs = prompt_logprobs[logprob_idx]
        if token_logprobs is None:
            print(f"  Token {i} (id={resp_token}): No logprobs (None)")
            continue

        if resp_token in token_logprobs:
            lp = token_logprobs[resp_token]
            lp_val = lp.logprob if hasattr(lp, 'logprob') else float(lp)
            total_logprob += lp_val
            matched += 1
            print(f"  Token {i} (id={resp_token}): logprob={lp_val:.4f}")
        else:
            available = list(token_logprobs.keys())[:5]
            print(f"  Token {i} (id={resp_token}): NOT in top-5, available: {available}")

    print(f"\n[*] Matched: {matched}/{len(response_tokens)}")
    print(f"[*] Total logprob: {total_logprob:.4f}")
    if matched > 0:
        print(f"[*] Average logprob: {total_logprob/matched:.4f}")

# 关键发现：prompt_logprobs 的长度
print("\n" + "="*60)
print("Key Findings:")
print("="*60)
print(f"prompt_logprobs length: {len(prompt_logprobs)}")
print(f"full_tokens length: {len(full_tokens)}")
print(f"prompt_logprobs[0] is None: {prompt_logprobs[0] is None}")

# 结论
print("\n[*] Conclusion:")
if len(prompt_logprobs) == len(full_tokens) + 1:
    print("    prompt_logprobs length = full_tokens length + 1")
    print("    prompt_logprobs[i] corresponds to full_tokens[i-1] for i >= 1")
elif len(prompt_logprobs) == len(full_tokens):
    print("    prompt_logprobs length = full_tokens length")
    print("    prompt_logprobs[i] corresponds to full_tokens[i-1] for i >= 1")
    print("    WARNING: Last token's logprob is NOT available!")
else:
    print(f"    Unexpected: prompt_logprobs length ({len(prompt_logprobs)}) != full_tokens length ({len(full_tokens)})")

del llm
torch.cuda.empty_cache()
print("\n[+] Test completed")
