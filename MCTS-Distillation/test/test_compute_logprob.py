#!/usr/bin/env python3
"""
测试 VLLMModel.compute_logprob 方法
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from mcts_llm import VLLMModel

# 模型路径
model_path = "/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"

print("="*60)
print("Testing VLLMModel.compute_logprob")
print("="*60)

# 创建模型
model = VLLMModel(model_name_or_path=model_path)

print("\n[*] Initializing model...")
if not model.initialize():
    print("[-] Failed to initialize model")
    sys.exit(1)
print("[+] Model initialized")

# 测试数据
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is 2+2?"},
]

# 测试不同的 response
responses = [
    "4",
    "The answer is 4.",
    "2 + 2 = 4",
    "I don't know.",
]

print("\n" + "="*60)
print("Testing compute_logprob")
print("="*60)

for response in responses:
    print(f"\n[*] Response: {response!r}")
    result = model.compute_logprob(messages, response)

    print(f"  log_prob: {result['log_prob']:.4f}")
    print(f"  log_prob_sum: {result['log_prob_sum']:.4f}")
    print(f"  entropy: {result['entropy']:.4f}")
    print(f"  n_tokens: {result['n_tokens']}")
    print(f"  length_normalized_prior: {result['length_normalized_prior']:.4f}")

# 测试与 generate 的一致性
print("\n" + "="*60)
print("Testing consistency with generate")
print("="*60)

print("\n[*] Generating response...")
gen_result = model.generate(messages, temperature=0.0, max_tokens=20)
print(f"[*] Generated: {gen_result.text!r}")
print(f"[*] Generated log_prob: {gen_result.log_prob:.4f}")
print(f"[*] Generated entropy: {gen_result.metadata.get('entropy', 0):.4f}")

print("\n[*] Computing logprob for generated response...")
comp_result = model.compute_logprob(messages, gen_result.text)
print(f"[*] Computed log_prob: {comp_result['log_prob']:.4f}")
print(f"[*] Computed entropy: {comp_result['entropy']:.4f}")

print("\n[+] Test completed")
model.close()
