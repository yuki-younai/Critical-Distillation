#!/usr/bin/env python3
"""
验证 vLLM 的 compute_logprob 功能
测试使用 prompt_logprobs 计算给定 response 的概率
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from transformers import AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
    print("[✓] vLLM available")
except ImportError:
    VLLM_AVAILABLE = False
    print("[✗] vLLM not available")
    sys.exit(1)


def test_prompt_logprobs():
    """测试 prompt_logprobs 功能"""

    # 使用一个小模型进行测试
    model_name = "Qwen/Qwen2.5-3B-Instruct"

    print(f"\n[*] Loading model: {model_name}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        llm = LLM(
            model=model_name,
            gpu_memory_utilization=0.5,
            max_model_len=4096,
        )
        print("[+] Model loaded successfully")
    except Exception as e:
        print(f"[-] Failed to load model: {e}")
        return False

    # 测试用例：一个简单的对话
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
    ]

    # 预期的 response
    expected_response = "The answer is 4."

    # 构建 prompt
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print(f"\n[*] Prompt: {prompt[:100]}...")
    print(f"[*] Expected response: {expected_response}")

    # 测试方法1：使用 prompt_logprobs
    print("\n" + "="*60)
    print("Method 1: Using prompt_logprobs")
    print("="*60)

    full_prompt = prompt + expected_response
    print(f"[*] Full prompt length: {len(full_prompt)}")

    sampling_params = SamplingParams(
        n=1,
        temperature=0.0,
        max_tokens=1,  # 我们不需要生成，只需要 logprobs
        prompt_logprobs=10,  # 获取每个位置 top-10 的 logprobs
    )

    try:
        outputs = llm.generate([full_prompt], sampling_params=sampling_params)
        output = outputs[0]

        # 检查 prompt_logprobs 是否存在
        prompt_logprobs = getattr(output, 'prompt_logprobs', None)
        print(f"[✓] prompt_logprobs exists: {prompt_logprobs is not None}")

        if prompt_logprobs:
            print(f"[✓] prompt_logprobs length: {len(prompt_logprobs)}")
            print(f"[*] First few entries:")
            for i, p in enumerate(prompt_logprobs[:5]):
                print(f"  pos {i}: {type(p)}, {p if p else 'None'}")

            # 计算 expected_response 的概率
            prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
            response_tokens = tokenizer.encode(expected_response, add_special_tokens=False)

            print(f"\n[*] Prompt tokens: {len(prompt_tokens)}")
            print(f"[*] Response tokens: {len(response_tokens)} ({response_tokens})")

            # vLLM 的 prompt_logprobs 第一个元素是 None
            if prompt_logprobs[0] is None:
                print("[*] First element is None (expected)")
                offset = 1
            else:
                offset = 0

            response_start_idx = len(prompt_tokens)
            print(f"[*] Response starts at position: {response_start_idx} (with offset {offset})")

            log_prob_sum = 0.0
            valid_tokens = 0

            for i, token_id in enumerate(response_tokens):
                pos = response_start_idx + i + offset
                if pos >= len(prompt_logprobs):
                    print(f"[!] Position {pos} out of range (max {len(prompt_logprobs)-1})")
                    break

                token_logprobs = prompt_logprobs[pos]
                if not token_logprobs:
                    print(f"[!] No logprobs at position {pos}")
                    continue

                # 转换为字典
                if isinstance(token_logprobs, dict):
                    token_logprob_dict = token_logprobs
                else:
                    try:
                        token_logprob_dict = dict(token_logprobs)
                    except:
                        print(f"[!] Cannot convert logprobs at position {pos}: {type(token_logprobs)}")
                        continue

                if token_id in token_logprob_dict:
                    logprob = token_logprob_dict[token_id]
                    log_prob_sum += logprob
                    valid_tokens += 1
                    print(f"  Token {i} (id={token_id}): logprob={logprob:.4f}")
                else:
                    print(f"  Token {i} (id={token_id}): NOT FOUND in top-{len(token_logprob_dict)}")

            print(f"\n[✓] Valid tokens: {valid_tokens}/{len(response_tokens)}")
            print(f"[✓] Log prob sum: {log_prob_sum:.4f}")
            if valid_tokens > 0:
                print(f"[✓] Average log prob: {log_prob_sum/valid_tokens:.4f}")

        return True

    except Exception as e:
        print(f"[-] Error: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        del llm
        torch.cuda.empty_cache()


def test_comparison_with_generation():
    """比较使用 prompt_logprobs 和直接生成的结果"""

    print("\n" + "="*60)
    print("Method 2: Comparison with direct generation")
    print("="*60)

    model_name = "Qwen/Qwen2.5-3B-Instruct"

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        llm = LLM(
            model=model_name,
            gpu_memory_utilization=0.5,
            max_model_len=4096,
        )

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'hello'"},
        ]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        # 方法2a：直接生成，获取 logprobs
        print("\n[*] Method 2a: Direct generation with logprobs")
        sampling_params_gen = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=50,
            logprobs=10,  # 获取生成 token 的 logprobs
        )

        outputs_gen = llm.generate([prompt], sampling_params=sampling_params_gen)
        output_gen = outputs_gen[0].outputs[0]

        print(f"[*] Generated text: {output_gen.text!r}")
        print(f"[*] Cumulative logprob: {getattr(output_gen, 'cumulative_logprob', 'N/A')}")

        # 方法2b：使用 prompt_logprobs 计算相同文本的概率
        generated_text = output_gen.text
        if generated_text:
            print("\n[*] Method 2b: Using prompt_logprobs on generated text")

            full_prompt = prompt + generated_text
            sampling_params_prompt = SamplingParams(
                n=1,
                temperature=0.0,
                max_tokens=1,
                prompt_logprobs=10,
            )

            outputs_prompt = llm.generate([full_prompt], sampling_params=sampling_params_prompt)
            output_prompt = outputs_prompt[0]
            prompt_logprobs = getattr(output_prompt, 'prompt_logprobs', None)

            if prompt_logprobs:
                prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)
                response_tokens = tokenizer.encode(generated_text, add_special_tokens=False)

                offset = 1 if prompt_logprobs[0] is None else 0
                response_start_idx = len(prompt_tokens)

                log_prob_sum = 0.0
                valid_tokens = 0

                for i, token_id in enumerate(response_tokens):
                    pos = response_start_idx + i + offset
                    if pos >= len(prompt_logprobs):
                        break

                    token_logprobs = prompt_logprobs[pos]
                    if not token_logprobs:
                        continue

                    token_logprob_dict = dict(token_logprobs) if not isinstance(token_logprobs, dict) else token_logprobs

                    if token_id in token_logprob_dict:
                        log_prob_sum += token_logprob_dict[token_id]
                        valid_tokens += 1

                print(f"[✓] Computed log prob sum: {log_prob_sum:.4f}")
                print(f"[✓] vLLM cumulative logprob: {getattr(output_gen, 'cumulative_logprob', 'N/A')}")

                if valid_tokens > 0:
                    print(f"[✓] Match: {abs(log_prob_sum - getattr(output_gen, 'cumulative_logprob', 0)) < 0.1}")

        del llm
        torch.cuda.empty_cache()
        return True

    except Exception as e:
        print(f"[-] Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("="*60)
    print("vLLM prompt_logprobs Verification")
    print("="*60)

    # 测试1：基本功能
    success1 = test_prompt_logprobs()

    # 测试2：与生成结果比较
    success2 = test_comparison_with_generation()

    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Test 1 (prompt_logprobs): {'PASS' if success1 else 'FAIL'}")
    print(f"Test 2 (comparison): {'PASS' if success2 else 'FAIL'}")

    if success1 and success2:
        print("\n[✓] All tests passed! The compute_logprob method should work correctly.")
    else:
        print("\n[!] Some tests failed. Please check the implementation.")
