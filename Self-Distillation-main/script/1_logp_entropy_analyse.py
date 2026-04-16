#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Knowledge Self-Distillation Log-Probability & Entropy Analysis Module

This script performs analysis on a dataset using:
1. vLLM for high-speed generation of Student responses.
2. Hugging Face Transformers for accurate log-probability and entropy calculation 
   (for both Student and Teacher prompts) and KL divergence.

Dependencies:
    - torch
    - transformers
    - pandas
    - scipy
    - numpy
    - tqdm
    - vllm

Usage:
    python 1_logp_entropy_analyse.py \
        --dataset_path data/tooluse_data/train_data.json \
        --model_path /path/to/model \
        --output_dir analysis_results
"""

import argparse
import os
import logging
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import pandas as pd
from scipy import stats
import json
import random
import gc

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Logp and Entropy Analysis for Self-Distillation")
    parser.add_argument("--dataset_path", type=str, required=False, help="Path to the dataset file (json)")
    parser.add_argument("--model_path", type=str, required=False, help="Path to the model or model identifier")
    parser.add_argument("--output_dir", type=str, default="plots", help="Directory to save output plots and data")
    parser.add_argument("--prefix", type=str, default="analysis", help="Prefix for output files")
    parser.add_argument("--max_new_tokens", type=int, default=50, help="Number of tokens to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--limit_samples", type=int, default=None, help="Limit number of samples for quick testing")
    return parser.parse_args()

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

def load_dataset(file_path):
    logger.info(f"Loading dataset from {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def prepare_prompts(dataset, tokenizer):
    """
    Prepare student and teacher prompts for the dataset.
    """
    processed_data = []
    
    for item in dataset:
        # Extract turn
        turn = item.get('turn', 1)
        if 'turn' not in item and isinstance(item.get('prompt'), list):
             turn = sum(1 for msg in item['prompt'] if msg.get('role') == 'user')

        # Student Prompt
        prompt_messages = item['prompt']
        if isinstance(prompt_messages, str):
            prompt_messages = [{"role": "user", "content": prompt_messages}]

        student_prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)

        # Teacher Prompt
        teacher_messages = item.get('teacher_prompt')
        if teacher_messages is None:
            # Fallback if missing, though user said it exists
            teacher_messages = prompt_messages
            
        if isinstance(teacher_messages, str):
            teacher_messages = [{"role": "user", "content": teacher_messages}]
            
        teacher_prompt_text = tokenizer.apply_chat_template(teacher_messages, tokenize=False, add_generation_prompt=True)

        processed_data.append({
            "original_item": item,
            "turn": turn,
            "student_prompt_text": student_prompt_text,
            "teacher_prompt_text": teacher_prompt_text,
            "student_prompt_messages": prompt_messages,
            "teacher_prompt_messages": teacher_messages
        })
        
    return processed_data

def generate_responses_vllm(args, processed_data):
    """
    Use vLLM to generate responses for all samples.
    """
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        raise ImportError("vLLM is required for generation.")

    logger.info("Initializing vLLM for generation...")
    gpu_count = torch.cuda.device_count()
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        tensor_parallel_size=gpu_count,
        gpu_memory_utilization=0.9, # Use more memory for generation
        device="cuda",
        enforce_eager=False
    )
    
    prompts = [d['student_prompt_text'] for d in processed_data]
    
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=1.0,
        top_p=1.0,
    )
    
    logger.info(f"Generating responses for {len(prompts)} samples...")
    outputs = llm.generate(prompts, sampling_params)
    
    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        processed_data[i]['response'] = generated_text
        
    # Clean up vLLM
    logger.info("Cleaning up vLLM...")
    from vllm.distributed.parallel_state import destroy_model_parallel
    destroy_model_parallel()
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    
    return processed_data

def compute_metrics_hf(model, tokenizer, text, prompt_len_tokens, vocab_size):
    """
    Compute logprobs, entropy, and probs for the *response* part of the text.
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs.input_ids
    
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits # [1, seq_len, vocab_size]
        
    # Shift logits and labels
    # logits[i] predicts input_ids[i+1]
    shift_logits = logits[0, :-1, :].contiguous()
    shift_labels = input_ids[0, 1:].contiguous()
    
    start_idx = prompt_len_tokens - 1
    if start_idx < 0: start_idx = 0
    
    relevant_logits = shift_logits[start_idx:]
    relevant_ids = shift_labels[start_idx:]
    
    probs = F.softmax(relevant_logits.float(), dim=-1) # [seq_len, vocab_size] cast to float32 for stability
    log_probs = F.log_softmax(relevant_logits.float(), dim=-1)
    
    # Gather log probability of the actual token
    token_logprobs = torch.gather(log_probs, 1, relevant_ids.unsqueeze(1)).squeeze(1)
    
    # Entropy: -sum(p * log p)
    # p * log_p
    p_log_p = probs * log_probs
    p_log_p[torch.isnan(p_log_p)] = 0
    entropy = -torch.sum(p_log_p, dim=-1)
    
    return token_logprobs.cpu().numpy(), entropy.cpu().numpy(), probs.cpu().numpy(), relevant_ids.cpu().numpy()

def analyze_with_hf(args, processed_data):
    """
    Use Hugging Face Transformers to compute metrics for both student and teacher contexts.
    """
    logger.info("Initializing Hugging Face model for analysis...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        trust_remote_code=True, 
        torch_dtype=torch.float16,
        device_map="auto"
    )
    model.eval()
    vocab_size = model.config.vocab_size
    
    json_results = []
    df_records = []
    
    logger.info("Computing metrics...")
    for item in tqdm(processed_data, desc="Analyzing"):
        response = item['response']
        
        # 1. Analyze Student Context (Student Prompt + Response)
        student_full_text = item['student_prompt_text'] + response
        s_prompt_tokens = len(tokenizer(item['student_prompt_text'])['input_ids'])
        
        s_logp, s_entropy, s_probs, token_ids = compute_metrics_hf(
            model, tokenizer, student_full_text, s_prompt_tokens, vocab_size
        )
        
        # 2. Analyze Teacher Context (Teacher Prompt + Response)
        teacher_full_text = item['teacher_prompt_text'] + response
        t_prompt_tokens = len(tokenizer(item['teacher_prompt_text'])['input_ids'])
        
        # Note: The response tokens should be identical, but tokenization might vary slightly 
        # if the prompt ends differently (space vs no space).
        # Usually it's fine if we just process the response part.
        # However, to compute KL, we need the distributions to be aligned token-by-token.
        # We assume the tokenizer produces the same tokens for the response part.
        
        t_logp, _, t_probs, t_ids = compute_metrics_hf(
            model, tokenizer, teacher_full_text, t_prompt_tokens, vocab_size
        )
        
        # Align lengths if necessary (though they should match if tokenization is consistent)
        min_len = min(len(s_logp), len(t_logp))
        
        sample_metrics = []
        
        # Accumulators for sample-level stats
        total_logp = 0.0
        total_entropy = 0.0
        total_forward_kl = 0.0
        total_reverse_kl = 0.0
        count_tokens = 0
        
        for i in range(min_len):
            # Manual safe calculation
            p = t_probs[i]
            q = s_probs[i]
            # Avoid division by zero
            q = np.maximum(q, 1e-12)
            p = np.maximum(p, 1e-12)
            
            # Forward KL: P(Teacher) || Q(Student) = sum(P * log(P/Q))
            forward_kl = np.sum(p * np.log(p / q))
            
            # Reverse KL: Q(Student) || P(Teacher) = sum(Q * log(Q/P))
            reverse_kl = np.sum(q * np.log(q / p))
            
            # Accumulate
            total_logp += s_logp[i]
            total_entropy += s_entropy[i]
            total_forward_kl += forward_kl
            total_reverse_kl += reverse_kl
            count_tokens += 1
            
            metric_entry = {
                "token_idx": i,
                "token": tokenizer.decode([token_ids[i]]),
                "logp": float(s_logp[i]),
                "entropy": float(s_entropy[i]),
                "kl_div": float(forward_kl), # Keeping original key for compatibility
                "forward_kl": float(forward_kl),
                "reverse_kl": float(reverse_kl)
            }
            sample_metrics.append(metric_entry)
            
            if i < 256: # Limit for CSV
                df_records.append({
                    "turn": item['turn'],
                    "token_idx": i,
                    "logp": float(s_logp[i]),
                    "entropy": float(s_entropy[i]),
                    "kl_div": float(forward_kl),
                    "forward_kl": float(forward_kl),
                    "reverse_kl": float(reverse_kl)
                })
        
        # Calculate means
        avg_logp = total_logp / count_tokens if count_tokens > 0 else 0.0
        avg_entropy = total_entropy / count_tokens if count_tokens > 0 else 0.0
        avg_forward_kl = total_forward_kl / count_tokens if count_tokens > 0 else 0.0
        avg_reverse_kl = total_reverse_kl / count_tokens if count_tokens > 0 else 0.0
        
        json_results.append({
            "turn": item['turn'],
            "prompt": item['student_prompt_messages'],
            "teacher_prompt": item['teacher_prompt_messages'],
            "response": response,
            "avg_logp": float(avg_logp),
            "avg_entropy": float(avg_entropy),
            "avg_forward_kl": float(avg_forward_kl),
            "avg_reverse_kl": float(avg_reverse_kl),
            "metrics": sample_metrics
        })
        
    return pd.DataFrame(df_records), json_results

def main():
    args = parse_args()
    set_seed(args.seed)
    
    if not args.model_path:
        args.model_path = "/data/szs/250010072/public/models/Qwen2.5-3B-Instruct"

    # 1. Load Data
    if args.dataset_path:
        raw_data = load_dataset(args.dataset_path)
        if args.limit_samples:
            raw_data = raw_data[:args.limit_samples]
        dataset = raw_data
    else:
        logger.warning("No dataset path provided, using dummy dataset")
        dataset = [{"prompt": "Hello", "golden_response": "Hi", "turn": 1}]

    # 2. Prepare Prompts
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    processed_data = prepare_prompts(dataset, tokenizer)
    
    # 3. Generate Responses (vLLM)
    processed_data = generate_responses_vllm(args, processed_data)
    
    # 4. Analyze (HF)
    df, json_results = analyze_with_hf(args, processed_data)
    
    # 5. Save Results
    os.makedirs(args.output_dir, exist_ok=True)
    
    csv_path = os.path.join(args.output_dir, f"{args.prefix}_stats.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Data saved to {csv_path}")
    
    json_path = os.path.join(args.output_dir, f"{args.prefix}_full_results.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)
    logger.info(f"Full JSON results saved to {json_path}")
    
    logger.info("Analysis complete. Use 1_plot_show.py to visualize results.")

if __name__ == "__main__":
    main()
