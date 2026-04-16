
from datasets import load_dataset
import random
import re
import pandas
from datasets import Dataset, DatasetDict, Features, Value
from datasets import concatenate_datasets
import os

import json
### Data
data_path = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/data/tooluse_data/eval_data.json"
### Data
# if "json" in data_path:
#     try:
#         with open(data_path, 'r', encoding='utf-8') as f:
#             datasets = [json.loads(line) for line in f if line.strip()]
#     except:
#         with open(data_path, 'r', encoding='utf-8') as f:
#                 datasets = json.load(f)
#     print(len(datasets))
#     print(datasets[0][0].keys())
#     #['prompt', 'name', 'description', 'nl_documentation', 'instruction', 'golden_answer']
#     print("prompt:", datasets[0][0]['prompt'])
#     print("instruction:", datasets[0][0]['instruction'])
#     print("golden_answer:", datasets[0][0]['golden_answer'])
#https://huggingface.co/datasets/math-ai/aime25/tree/main
dataset = load_dataset("json", data_files=data_path, split="train")

def process_fn(example, idx):

    data = {
        "data_source": "multi-tool",
        "prompt": [
            {"role": "user", "content": example['prompt']}
        ],
        "ability": "tool",
        "reward_model": {
            "style": "rule",
            "ground_truth": example['golden_answer']
        },
        "extra_info": {
            "split": "test",
            "index": idx,
            "reference": "None",
            "original_prompt": example['instruction'],
            "prefix": "None",
        },
    }
    return data

dataset = dataset.map(function=process_fn, with_indices=True, remove_columns=dataset.column_names)
print(dataset)
print(dataset[0])

local_dir="data/math-benchmark"
#dataset.to_parquet(os.path.join(local_dir, "aime25.parquet"))
dataset.save_to_disk("data/easy-eval-dataset/tooluse")





















