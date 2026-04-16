#!/usr/bin/env python3
"""
测试 Hugging Face Qwen2-7B-Instruct 模型
"""
import datasets
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Patch vllm to handle "(deleted)" in libcudart path
try:
    import vllm.distributed.device_communicators.cuda_wrapper as cuda_wrapper
    
    if not hasattr(cuda_wrapper, "_original_find_loaded_library"):
        cuda_wrapper._original_find_loaded_library = cuda_wrapper.find_loaded_library
    
    def patched_find_loaded_library(lib_name):
        path = cuda_wrapper._original_find_loaded_library(lib_name)
        if path and " (deleted)" in path:
            print(f"Patching libcudart path: {path}")
            path = path.replace(" (deleted)", "")
        return path
        
    cuda_wrapper.find_loaded_library = patched_find_loaded_library
except ImportError:
    pass

#"/data3/public/model/Qwen2.5-3B"
MODEL_ID = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/output/Qwen2.5-7B-Instruct/checkpoint-252"        # 可换成 0.5B/1.5B/72B 等其他版本
DEVICE   = "cuda:0"                          # GPU/CPU 自动选择

def chat_sglang(user_prompt: str, history=None, max_new_tokens=4096):
    import asyncio
    from transformers import AutoTokenizer
    import sglang.srt.entrypoints.engine as sglang_engine
    from sglang.srt.sampling.sampling_params import SamplingParams
    """使用 SGLang 进行对话生成"""
    print("初始化 SGLang 引擎...")
    
    # 创建 SGLang 引擎
    engine = sglang_engine.Engine(
        model_path=MODEL_ID,
        dtype="bfloat16",
        mem_fraction_static=0.7,
        enable_memory_saver=True,
        tp_size=1,
        attention_backend="flashinfer"
    )
    
    print("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    
    # 设置采样参数
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=0.95,
        max_new_tokens=max_new_tokens,
        seed=42
    )
    
    # 准备消息
    messages = [{"role": "user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    
    print("开始生成...")
    
    async def generate():
        # 异步生成
        outputs = await engine.generate(text, sampling_params)
        return outputs.text
    
    # 运行异步生成
    response = asyncio.run(generate())
    
    # 清理引擎
    engine.shutdown()
    
    return response


import math


def _calc_entropy(logprobs):
        if not logprobs:
            return 0.0
        p_list = [math.exp(l) for l in logprobs]
        entropy = -sum(p * l for p, l in zip(p_list, logprobs))
        return entropy

def chat_vllm(user_prompt: str, history=None, max_new_tokens=4096):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL_ID,
        gpu_memory_utilization= 0.7,
        tensor_parallel_size=1,
        device = DEVICE, 
        enable_prefix_caching=True,
        dtype="bfloat16",
        enable_sleep_mode=True, 
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    sampling_params = SamplingParams(
                n=1,
                temperature=0.7,
                top_p=0.95, 
                max_tokens=max_new_tokens,
                skip_special_tokens=False ,
                seed=42,
                logprobs = 5,
            )
    
    messages = [{"role":"user", "content": user_prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    outputs = llm.generate([text], sampling_params=sampling_params, use_tqdm=True)
    response_single = [o.text for o in outputs[0].outputs]

    vocab_size = len(tokenizer.get_vocab())
    entropy_norm_factor = math.log(vocab_size)
    current_entropy_dict = {}
    for i in range(len(outputs)):
        output = outputs[i]
        logprobs = []
        tokens = output.outputs[0].token_ids
        #整理下面代码
        for j in range(min(20, len(tokens))):
            try:
                logprob_info = output.outputs[0].logprobs[j]
            except Exception:
                logprob_info = output.outputs[0].logprobs[-1]
            token_list = list(logprob_info.values())
            token_logprobs = [token.logprob for token in token_list]
            logprobs.extend(token_logprobs)
        if logprobs:
            entropy = _calc_entropy(logprobs) / entropy_norm_factor
        else:
            entropy = 0.0
        current_entropy_dict[i] = entropy
    print(current_entropy_dict)

    
    return response_single
    

def chat_huggingface(user_prompt: str, history=None, max_new_tokens=4096):
    print("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    print("加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        device_map=DEVICE,
        attn_implementation='flash_attention_2',
        trust_remote_code=True,
    )
    """单轮对话"""
    messages = [{"role":"user", "content": user_prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        use_fast=False,          # 强制用 slow
        add_generation_prompt=True,
    )
    text = user_prompt
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=0.9
        )

    # 只保留新生成的 id
    new_ids = generated[0][len(inputs.input_ids[0]):]
    response = tokenizer.decode(new_ids, skip_special_tokens=False)

    return response

if __name__ == "__main__":
    
    import json
    ### Data
    data_path = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/data/tooluse_data/eval_data.json"
    ### Data
    if "json" in data_path:
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                datasets = [json.loads(line) for line in f if line.strip()]
        except:
            with open(data_path, 'r', encoding='utf-8') as f:
                    datasets = json.load(f)
        print(len(datasets))
        print(datasets[0][0].keys())
        #['prompt', 'name', 'description', 'nl_documentation', 'instruction', 'golden_answer']
        print("prompt:", datasets[0][0]['prompt'])
        print("instruction:", datasets[0][0]['instruction'])
        print("golden_answer:", datasets[0][0]['golden_answer'])
    prompt = datasets[0][0]['prompt']
    print(">>>", prompt)
    responses  = chat_vllm(prompt, max_new_tokens=200)
    print("<<<", responses )
    


