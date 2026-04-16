import json
import re
from datasets import  load_dataset, load_from_disk
import pandas as pd

### Data
data_path = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/data/tooluse_data/train_data.json"
### Data
if "json" in data_path:
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            datasets = [json.loads(line) for line in f if line.strip()]
    except:
        with open(data_path, 'r', encoding='utf-8') as f:
                datasets = json.load(f)
    print(len(datasets[0]))
    idx = 12
    print(datasets[0][idx].keys())
    #['prompt', 'name', 'description', 'nl_documentation', 'instruction', 'golden_answer'， golden_response]
    print("prompt:", datasets[0][idx]['prompt'])
    print("instruction:", datasets[0][idx]['instruction'])
    print("golden_answer:", datasets[0][idx]['golden_answer'])
    print("golden_response:", datasets[0][idx]['golden_response'])
        
    # 打印第一条数据的键
elif "csv" in data_path:
    datasets = pd.read_csv(data_path)
elif "parquet" in data_path:
    datasets = load_dataset("parquet", data_files=data_path)['train']
    print(datasets[0])
    print(len(datasets))
else:
    datasets = load_dataset(data_path)
    print(len(datasets['train']))
    #dict_keys(['source', 'messages', 'num_turns'])
    print(datasets['train'][23].keys())
    #print(datasets['train'][23]['messages'])
    print(datasets['train'][23]['num_turns'])
    #print(datasets['train'][23]['messages'])
    #检查是否存在一条数据完全没有assistant字段
    for data in datasets['test']:
        messages = data['messages']
        # 检查是否存在一条数据完全没有assistant字段
        if all(message['role'] != 'assistant' for message in messages):
            print(data)
            break




