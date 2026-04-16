import json
import re
from datasets import  load_dataset, load_from_disk
import pandas as pd

### Data
root_path = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agentenv/result/SDFTv4-Reverse-Qwen2.5-7B-Instruct"
model_name = root_path.split("/")[-1]

task_name = ["alfworld", "textcraft", "sciworld","babyai"]

for task in task_name:
    data_path = root_path + "/" + model_name + "_" + task + "_result.jsonl"
    ### Data
    if "json" in data_path:
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                datasets = [json.loads(line) for line in f if line.strip()]
        except:
            with open(data_path, 'r', encoding='utf-8') as f:
                    datasets = json.load(f)
        print(len(datasets))

    total_turn_num = 0
    for data in datasets:
        messages = data["conversations"]
        turn_num = len(messages)
        total_turn_num += turn_num
        
    print("{} avg_turn_num: {}".format(task, total_turn_num/len(datasets)))














    
    