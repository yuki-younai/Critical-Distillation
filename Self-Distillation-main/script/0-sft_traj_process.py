import json
import os
import copy
import re

# Dataset configuration
root_dir = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-v1"
DATASETS = {
    "babyai": os.path.join(root_dir, "babyai_train.json"),
    "alfworld": os.path.join(root_dir, "alfworld_train.json"),
    "sciworld": os.path.join(root_dir, "sciworld_train.json"),
    "textcraft": os.path.join(root_dir, "textcraft_train.json")
}

# Target path
OUTPUT_PATH = "data/agent_trajl-sft/train_data.json"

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
    
    processed_examples = []
    token_lengths = []
    
    for item in datasets:
        conversations = item.get('conversations', [])
        temp = {"data_source": name, "messages": [], "num_turns": len(conversations)}
        for i, turn in enumerate(conversations):
            role = turn['from']
            content = turn['value']
            
            if role == 'human':
                temp["messages"].append({"role": "user", "content": content})
            elif role == 'gpt':
                temp["messages"].append({"role": "assistant", "content": content})
                
        processed_examples.append(temp)
        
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
        with open(individual_output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset_examples, f, indent=4, ensure_ascii=False)
        print(f"Saved {name} dataset to {os.path.abspath(individual_output_path)}")
        
        all_processed_data.extend(dataset_examples)
    
    # Save merged data
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(all_processed_data, f, indent=4, ensure_ascii=False)
    
    print(f"Total processed examples: {len(all_processed_data)}")
    print(f"Saved merged dataset to {os.path.abspath(OUTPUT_PATH)}")

if __name__ == "__main__":
    main()
