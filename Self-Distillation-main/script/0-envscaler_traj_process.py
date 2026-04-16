import json
import os
import copy
import re
from string import Template
from tqdm import tqdm
# Dataset configuration
root_dir = "/data/szs/250010072/gwy/Agent-Data/EnvScaler/XXHStudyHard/EnvScaler-SFT-Traj-9K/alpaca_mask_history_envscaler_sft_traj_9k.json"
DATASETS = {
    "envscaler": root_dir,
}

# Target path
OUTPUT_PATH = "data/envscaler_trajl-v1/train_data.json"

def extract_golden_action(content):
    """
    Extracts the action from the GPT response content.
    <tool_call>*</tool_call>
    """
    match = re.search(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def process_dataset(name, path, tokenizer):
    print(f"Loading {name} data from {path}...")
    try:
        with open(path, 'r', encoding='utf-8') as f:
            datasets = json.load(f)
    except json.JSONDecodeError:
        print(f"JSON decode error for {name}, trying lines...")
        with open(path, 'r', encoding='utf-8') as f:
            datasets = [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        print(f"File not found: {path}")
        return []
    
    print(f"Loaded {len(datasets)} conversations from {name}.")
    #选随机40000个
    import random
    datasets = random.sample(datasets, 40000)
    processed_examples = []
    token_lengths = []
    idx  = 0
    for item in tqdm(datasets):
        message = []
        instruction = item["instruction"]
        output = item["output"]
        system = item["system"]
        history = item["history"]
        message.append({
            "role": "system",
            "content": system
        })
        for h in history:
            message.append({
                "role": "user",
                "content": h[0]
            })
            message.append({
                "role": "assistant",
                "content": h[1]
            })
        teacher_message = copy.deepcopy(message)
        message.append({
            "role": "user",
            "content": instruction
        })
        teacher_prompt = Template("""
                                    $orig_content
                                    This is an example for a response to the next action:
                                    $output_text
                                    Now answer with a response of your own, including the thinking process.
                                    """)
        golden_action = extract_golden_action(output)
        teacher_inst = teacher_prompt.substitute(
            orig_content=instruction,
            output_text=golden_action
        )
        
        teacher_message.append({
            "role": "user",
            "content": teacher_inst
        })

        example = {
            "prompt": message,
            "teacher_prompt": teacher_message,
        }
        example["idx"] = idx
        idx += 1
        processed_examples.append(example)
        # Calculate token length for the prompt trajectory
        try:
            # Use apply_chat_template to get accurate token count for the conversation history
            input_ids = tokenizer.apply_chat_template(example['prompt'], tokenize=True)
            token_lengths.append(len(input_ids))
        except Exception as e:
            # Fallback or simple warning if template fails
            # print(f"Warning: Tokenization failed for an example in {name}: {e}")
            pass
                        
    if token_lengths:
        avg_len = sum(token_lengths) / len(token_lengths)
        max_len = max(token_lengths)
        print(f"Dataset: {name} | Processed: {len(processed_examples)} | Avg Token Length: {avg_len:.2f} | Max Token Length: {max_len}")
    else:
        print(f"Dataset: {name} | Processed: {len(processed_examples)} | No token length stats available.")

    return processed_examples

import argparse
from transformers import AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, default="/data/szs/250010072/public/models/Qwen2.5-3B-Instruct", help="Path to the model or model identifier")
    args = parser.parse_args()

    all_processed_data = []
    
    print(f"Loading tokenizer from {args.model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    output_dir = os.path.dirname(OUTPUT_PATH)
    os.makedirs(output_dir, exist_ok=True)

    for name, path in DATASETS.items():
        dataset_examples = process_dataset(name, path, tokenizer)
        
        # Save individual dataset
        individual_output_path = os.path.join(output_dir, f"{name}_train.json")
        # with open(individual_output_path, 'w', encoding='utf-8') as f:
        #     json.dump(dataset_examples, f, indent=4, ensure_ascii=False)
        # print(f"Saved {name} dataset to {os.path.abspath(individual_output_path)}")
        
        all_processed_data.extend(dataset_examples)
    
    # Save merged data
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(all_processed_data, f, indent=4, ensure_ascii=False)
    
    print(f"Total processed examples: {len(all_processed_data)}")
    print(f"Saved merged dataset to {os.path.abspath(OUTPUT_PATH)}")

if __name__ == "__main__":
    main()
