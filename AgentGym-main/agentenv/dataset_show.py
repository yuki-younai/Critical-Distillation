import json
#"/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agentenv/result/Qwen2.5-3B-Instruct/Qwen2.5-3B-Instruct_alfworld_result.jsonl"
#json读取文件内容

data_path = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agentenv/result/SDFTv1-2-Qwen2.5-3B-Instruct/SDFTv1-2-Qwen2.5-3B-Instruct_alfworld_result.jsonl"
with open(data_path, "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

print(len(data))
print(data[0].keys())

total_turn = 0
for item in data:
    conv = item['conversations']
    total_turn += len(conv)

print("Avg turn:", total_turn / len(data)//2)

