import torch
import sys
import time
import random
import argparse
import numpy as np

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

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

class VLLM_models:
    def __init__(self, model_name_or_path, device=0, gpu_memory_utilization=0.8, tensor_parallel_size=1):

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        gpu_count = torch.cuda.device_count()
        tensor_parallel_size = gpu_count
        config = AutoConfig.from_pretrained(model_name_or_path)
        max_model_len = getattr(config, 'max_position_embeddings', None)
        max_model_len = min(max_model_len, 18192) if max_model_len is not None else None

        self.llm = LLM(
            model=model_name_or_path,
            gpu_memory_utilization= gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            dtype="bfloat16",
            # enable_sleep_mode=True, 
        )
        #self.llm.sleep(2)
        torch.cuda.empty_cache()

    def generate(self, messages, apply_chat_template=None, max_model_len=8196, temperature=0, top_p=1.0, num_generation=1, enable_thinking=None):
        torch.cuda.empty_cache()
        #self.llm.wake_up()
        self.sampling_params = SamplingParams(
            n=num_generation,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_model_len,
            seed=int(time.time_ns()),
        )
        if apply_chat_template==None:
            extra_kwargs = {}
            if enable_thinking is not None:
                extra_kwargs["enable_thinking"] = enable_thinking
                
            prompts = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **extra_kwargs
            )
        else:
            prompts = list(map(apply_chat_template, messages))


        outputs = self.llm.generate(prompts, sampling_params=self.sampling_params, use_tqdm=True)
        #self.llm.sleep(2)
        torch.cuda.empty_cache()
        return outputs