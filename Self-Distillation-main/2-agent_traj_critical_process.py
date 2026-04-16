import json
import os
import copy
import re
from string import Template

# Dataset configuration
root_dir = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/data/agent_trajl-sft-critical"
DATASETS = {
    "babyai": os.path.join(root_dir, "babyai_train.json"),
    "alfworld": os.path.join(root_dir, "alfworld_train.json"),
    "sciworld": os.path.join(root_dir, "sciworld_train.json"),
    "textcraft": os.path.join(root_dir, "textcraft_train.json")
}

# Target path
OUTPUT_PATH = "data/agent_trajl-v4-critical/train_data.json"

def extract_golden_action(content):
    """
    Extracts the action from the GPT response content.
    Handles variations like:
    - "Action: move forward"
    - "Action:\nmove forward"
    """
    if "Action:" in content:
        parts = content.split("Action:")
        if len(parts) > 1:
            # Take the last part and strip whitespace
            return parts[-1].strip()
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
    
    processed_examples = []
    token_lengths = []
    idx  = 0
    item_idx = 0
    for item in datasets:
        conversations = item.get('messages', item.get('conversations', []))
        critical_indices = set(item.get('critical_indices', []))
        history_messages = []
        item_idx += 1
        for i, turn in enumerate(conversations):
            role = turn.get('role', turn.get('from'))
            content = turn.get('content', turn.get('value'))
            
            if role in ('human', 'user'):
                history_messages.append({"role": "user", "content": content})
                
                # Check if the next turn is GPT to get the golden action
                if i + 1 < len(conversations):
                    next_turn = conversations[i + 1]
                    next_role = next_turn.get('role', next_turn.get('from'))
                    if next_role not in ('gpt', 'assistant'):
                        continue
                    if (i + 1) not in critical_indices:
                        continue
                    gpt_response = next_turn.get('content', next_turn.get('value'))
                    golden_action = extract_golden_action(gpt_response)
                    
                    if golden_action:
                        # Construct teacher prompt
                        teacher_prompt = copy.deepcopy(history_messages)
                        # Append the golden action instruction to the last user message
                        # Note: We append it as a hint/instruction\
                        teacher_prompt_template = Template("""$orig_content This is an golden action you: Action: $output_text Now answer with a response of your own, including the thinking process.""")
                        
                        instruction = teacher_prompt[-1]['content'] 
                        # teacher_inst = teacher_prompt_template.substitute(
                        #                     orig_content=instruction,
                        #                     output_text=golden_action
                        #                 )
                        teacher_inst = instruction + "\nThere is a golden action you should follow: " + golden_action
                        teacher_prompt[-1]['content'] = teacher_inst
                        example = {
                            "prompt": copy.deepcopy(history_messages),
                            "teacher_prompt": teacher_prompt
                        }
                        example['response'] = gpt_response
                        example['golden_action'] = "Action: " + golden_action
                        example["idx"] = idx
                        example["item_idx"] = item_idx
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
            
            elif role in ('gpt', 'assistant'):
                history_messages.append({"role": "assistant", "content": content})
                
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
