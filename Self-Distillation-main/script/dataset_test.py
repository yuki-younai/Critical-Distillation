import json
from datasets import load_dataset


#"Self-Distillation-main/data/envscaler_trajl-v1/envscaler_train.json"
#只取前40000条数据并另存为envscaler_train_40000.json
with open("data/envscaler_trajl-v1/envscaler_train_40000.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(data[0])