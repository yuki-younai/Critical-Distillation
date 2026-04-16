#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SFT Data Analysis Module (Log-Probability & Entropy)

This script performs analysis on SFT data (messages format) by calculating 
log-probabilities and entropy for the last assistant response in the prompt messages.
It does NOT perform generation (rollout) and does NOT calculate KL divergence.

Usage:
    python 2_sft_data_analyse.py \
        --dataset_path data/sft_data.json \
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
import json
import random
import sys
import copy
import matplotlib.pyplot as plt
import seaborn as sns

def plot_sft_filter_figures(df, output_dir, prefix):
    """
    Generate plots for SFT filter analysis (sample-level metrics).
    """
    logger.info("Generating SFT Filter Analysis plots...")
    
    # Set style and context for publication-quality plots
    sns.set_theme(style="whitegrid", context="talk")
    # Use a colorblind-friendly palette
    colors = sns.color_palette("deep")
    
    # Set font settings
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. Distribution of LogP (Prompt vs Teacher) for Response
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    if 'response_mean_logp_prompt' in df.columns:
        sns.kdeplot(df['response_mean_logp_prompt'], ax=ax1, color=colors[0], label='Response LogP (Prompt)', fill=True, alpha=0.3)
    if 'response_mean_logp_teacher' in df.columns:
        sns.kdeplot(df['response_mean_logp_teacher'], ax=ax1, color=colors[1], label='Response LogP (Teacher)', fill=True, alpha=0.3)
    ax1.set_title(f"Distribution of Response Log Probabilities ({prefix})")
    ax1.set_xlabel("Mean Log Probability")
    ax1.legend()
    fig1.savefig(os.path.join(output_dir, f"{prefix}_response_logp_dist.png"))
    plt.close(fig1)

    # 2. Distribution of LogP (Prompt vs Teacher) for Golden
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    if 'golden_mean_logp_prompt' in df.columns:
        sns.kdeplot(df['golden_mean_logp_prompt'], ax=ax2, color=colors[2], label='Golden LogP (Prompt)', fill=True, alpha=0.3)
    if 'golden_mean_logp_teacher' in df.columns:
        sns.kdeplot(df['golden_mean_logp_teacher'], ax=ax2, color=colors[3], label='Golden LogP (Teacher)', fill=True, alpha=0.3)
    ax2.set_title(f"Distribution of Golden Action Log Probabilities ({prefix})")
    ax2.set_xlabel("Mean Log Probability")
    ax2.legend()
    fig2.savefig(os.path.join(output_dir, f"{prefix}_golden_logp_dist.png"))
    plt.close(fig2)

    # 3. Scatter: Prompt LogP vs Teacher LogP (Response)
    if 'response_mean_logp_prompt' in df.columns and 'response_mean_logp_teacher' in df.columns:
        fig3, ax3 = plt.subplots(figsize=(8, 8))
        sns.scatterplot(data=df, x='response_mean_logp_prompt', y='response_mean_logp_teacher', ax=ax3, alpha=0.5, color=colors[4])
        # Add y=x line
        lims = [
            np.min([ax3.get_xlim(), ax3.get_ylim()]),  # min of both axes
            np.max([ax3.get_xlim(), ax3.get_ylim()]),  # max of both axes
        ]
        ax3.plot(lims, lims, 'k--', alpha=0.75, zorder=0)
        ax3.set_title(f"Response LogP: Prompt vs Teacher ({prefix})")
        fig3.savefig(os.path.join(output_dir, f"{prefix}_response_logp_scatter.png"))
        plt.close(fig3)

    # 4. Distribution of Differences
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    if 'diff_response_prob' in df.columns:
        sns.histplot(df['diff_response_prob'], ax=ax4, color=colors[5], kde=True, label='Diff Response Prob (Prompt - Teacher)')
    if 'diff_golden_prob' in df.columns:
        sns.histplot(df['diff_golden_prob'], ax=ax4, color=colors[6], kde=True, label='Diff Golden Prob (Prompt - Teacher)', alpha=0.5)
    ax4.set_title(f"Distribution of Probability Differences ({prefix})")
    ax4.legend()
    fig4.savefig(os.path.join(output_dir, f"{prefix}_prob_diff_dist.png"))
    plt.close(fig4)


# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Logp and Entropy Analysis for SFT Data")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the dataset file (json)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the model or model identifier")
    parser.add_argument("--output_dir", type=str, default="plots", help="Directory to save output plots and data")
    parser.add_argument("--prefix", type=str, default="sft_analysis", help="Prefix for output files")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--limit_samples", type=int, default=None, help="Limit number of samples")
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

def compute_metrics(model, tokenizer, text, prompt_len_tokens):
    """
    Compute logprobs, probs and entropy for the response part (after prompt_len_tokens).
    """
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_ids = inputs.input_ids
    
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits # [1, seq_len, vocab_size]
        
    # Shift logits and labels
    shift_logits = logits[0, :-1, :].contiguous()
    shift_labels = input_ids[0, 1:].contiguous()
    
    # Calculate start index in shifted array
    start_idx = prompt_len_tokens - 1
    if start_idx < 0: start_idx = 0
    
    relevant_logits = shift_logits[start_idx:]
    relevant_ids = shift_labels[start_idx:]
    
    # Cast to float32 for stability
    probs = F.softmax(relevant_logits.float(), dim=-1) 
    log_probs = F.log_softmax(relevant_logits.float(), dim=-1)
    
    # Gather log probability and probability of the actual token
    token_logprobs = torch.gather(log_probs, 1, relevant_ids.unsqueeze(1)).squeeze(1)
    token_probs = torch.gather(probs, 1, relevant_ids.unsqueeze(1)).squeeze(1)
    
    # Entropy
    p_log_p = probs * log_probs
    p_log_p[torch.isnan(p_log_p)] = 0
    entropy = -torch.sum(p_log_p, dim=-1)
    
    return token_logprobs.cpu().numpy(), token_probs.cpu().numpy(), entropy.cpu().numpy(), relevant_ids.cpu().numpy()

def analyze_data(args, dataset, model, tokenizer):
    json_results = []
    df_records = []
    
    count = 0
    for i, item in enumerate(tqdm(dataset, desc="Analyzing SFT Data")):
        if args.limit_samples and count >= args.limit_samples:
            break
            
        # Extract inputs according to user requirement
        prompt_msgs = item.get('prompt')
        teacher_prompt_msgs = item.get('teacher_prompt')
        response_str = item.get('response')
        golden_action_str = item.get('golden_action')

        # Fallback to old behavior if keys are missing (optional, but good for robustness)
        if prompt_msgs is None or teacher_prompt_msgs is None:
            logger.warning(f"Sample {i} missing prompt or teacher_prompt. Skipping.")
            continue
            
        def process_pair(context_msgs, target_str):
            if not target_str:
                return None
            
            # Construct full conversation
            msgs = copy.deepcopy(context_msgs)
            msgs.append({"role": "assistant", "content": target_str})
            
            # Apply template
            # Get prompt text (context + generation prompt)
            try:
                prompt_text = tokenizer.apply_chat_template(context_msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                # Fallback if add_generation_prompt is not supported or context is empty
                prompt_text = tokenizer.apply_chat_template(context_msgs, tokenize=False)

            # Get full text
            full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
            
            # Tokenize to get lengths
            prompt_tokens = tokenizer(prompt_text, return_tensors="pt")['input_ids'][0]
            prompt_len = len(prompt_tokens)
            
            # Compute metrics
            logp, probs, entropy, ids = compute_metrics(model, tokenizer, full_text, prompt_len)
            
            return {
                "logp": logp,
                "probs": probs,
                "entropy": entropy,
                "ids": ids,
                "full_text": full_text
            }

        # 1. Prompt + Response
        res_p_r = process_pair(prompt_msgs, response_str)
        # 2. Prompt + Golden
        res_p_g = process_pair(prompt_msgs, golden_action_str)
        # 3. Teacher + Response
        res_t_r = process_pair(teacher_prompt_msgs, response_str)
        # 4. Teacher + Golden
        res_t_g = process_pair(teacher_prompt_msgs, golden_action_str)
        
        if not (res_p_r and res_p_g and res_t_r and res_t_g):
            logger.warning(f"Sample {i} failed processing pairs. Skipping.")
            continue

        # Calculate differences (Sequence Average Token Probability Difference)
        
        # Diff Response: P(r|p) - P(r|t)
        if np.array_equal(res_p_r['ids'], res_t_r['ids']):
            diff_prob_response = res_p_r['probs'] - res_t_r['probs']
            avg_diff_response = np.mean(diff_prob_response)
        else:
            avg_diff_response = np.mean(res_p_r['probs']) - np.mean(res_t_r['probs'])
            
        # Diff Golden: P(g|p) - P(g|t)
        if np.array_equal(res_p_g['ids'], res_t_g['ids']):
            diff_prob_golden = res_p_g['probs'] - res_t_g['probs']
            avg_diff_golden = np.mean(diff_prob_golden)
        else:
             avg_diff_golden = np.mean(res_p_g['probs']) - np.mean(res_t_g['probs'])

        # Store results
        record = {
            "sample_id": count,
            
            "response_mean_logp_prompt": float(np.mean(res_p_r['logp'])),
            "response_mean_prob_prompt": float(np.mean(res_p_r['probs'])),
            
            "response_mean_logp_teacher": float(np.mean(res_t_r['logp'])),
            "response_mean_prob_teacher": float(np.mean(res_t_r['probs'])),
            
            "golden_mean_logp_prompt": float(np.mean(res_p_g['logp'])),
            "golden_mean_prob_prompt": float(np.mean(res_p_g['probs'])),
            
            "golden_mean_logp_teacher": float(np.mean(res_t_g['logp'])),
            "golden_mean_prob_teacher": float(np.mean(res_t_g['probs'])),
            
            "diff_response_prob": float(avg_diff_response),
            "diff_golden_prob": float(avg_diff_golden)
        }
        df_records.append(record)
        
        json_results.append({
            "sample_id": count,
            "inputs": item,
            "metrics": record
        })
        
        count += 1

    return pd.DataFrame(df_records), json_results

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Load Model
    logger.info(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        trust_remote_code=True, 
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    model.eval()
    
    # Load Data
    dataset = load_dataset(args.dataset_path)
    
    # Analyze
    df, json_results = analyze_data(args, dataset, model, tokenizer)
    
    # Save Results
    os.makedirs(args.output_dir, exist_ok=True)
    
    csv_path = os.path.join(args.output_dir, f"{args.prefix}_stats.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Data saved to {csv_path}")
    
    json_path = os.path.join(args.output_dir, f"{args.prefix}_full_results.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, cls=NumpyEncoder, indent=2, ensure_ascii=False)
    logger.info(f"Full JSON results saved to {json_path}")
    
    # Plotting
    if not df.empty:
        logger.info("Generating plots...")
        try:
            plot_sft_filter_figures(df, args.output_dir, args.prefix)
        except Exception as e:
            logger.error(f"Plotting failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        logger.info("Skipping plotting (empty data).")

if __name__ == "__main__":
    main()
