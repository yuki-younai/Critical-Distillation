
import os
import torch
from vllm import LLM, SamplingParams

print("--- vLLM Functional Test ---")

model_path = "/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"

try:
    print(f"Loading model from {model_path}...")
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.5, # Use less memory for test
        max_model_len=1024          # Short context for quick test
    )
    
    prompts = ["Hello, my name is"]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=10)
    
    print("Generating...")
    outputs = llm.generate(prompts, sampling_params)
    
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
        
    print("SUCCESS: vLLM generation completed.")

except Exception as e:
    print(f"FAILURE: vLLM run failed: {e}")
    import traceback
    traceback.print_exc()
