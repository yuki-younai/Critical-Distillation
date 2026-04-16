import json
import openai
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
from datasets import  load_dataset, load_from_disk
import pandas as pd
from tqdm import tqdm

# --- 配置 ---
API_KEY = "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"
MAX_WORKERS = 8  # 并行线程数，根据你的 API 限制调整
SELECTION_RATIO = 0.3
MODEL_NAME = "deepseek/deepseek-v3.2-exp"

client = openai.OpenAI(api_key=API_KEY, base_url="https://openrouter.ai/api/v1")

# 1. 定义 ATLAS 核心筛选提示词 (基于论文附录 D.1) [cite: 160, 552]
SYSTEM_PROMPT = """You are an expert agent behavior analyzer. 
Your goal is to identify critical steps in expert trajectories that significantly increase the likelihood of task success. [cite: 553]

Critical steps include:
- Plan Creation: Formulating sub-goals based on observations. [cite: 144]
- Critical Observation: Identifying key information from the environment. [cite: 145]
- Critical Action: Decisive actions that advance the objective. [cite: 146]
- Self Correction: Recalling and adjusting after failures or sub-optimal steps. [cite: 148]"""
# --- 核心逻辑 ---

def parse_trajectory_to_text(data):
    """解析 JSON 轨迹为带索引的文本 [cite: 119, 120]"""
    formatted_turns = []
    conversations = data["messages"]
    step_idx = 1
    # 跳过前两项（系统指令和握手）
    for i in range(2, len(conversations), 2):
        if i + 1 < len(conversations):
            obs = conversations[i]["content"]
            action_thought = conversations[i+1]["content"]
            formatted_turns.append(f"Step-{step_idx}:\nObservation: {obs}\nAgent: {action_thought}")
            step_idx += 1
    return "\n\n".join(formatted_turns)

def get_critical_steps_from_gpt(trajectory_text):
    """调用 GPT-4o 识别关键步骤"""
    prompt = f"""Task Description:
    1. Induce a high-level plan or strategy based on the expert conversation. 
    2. Based on this plan, identify the most critical action steps. A maximum of {SELECTION_RATIO*100}% steps may be chosen. 
    3. Provide a detailed explanation for each chosen step (category and reason). 

    Expert Conversation:
    {trajectory_text}

    Answer Format:
    1. The high-level plan is: [Summary]
    2. The critical steps are: [index1, index2, ...]
    3. Reason: [Category and justification for each selected step]"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )
        content = response.choices[0].message.content
        # 使用正则提取步骤索引，例如从 "[1, 3]" 中提取 [1, 3]没注意[]
        match = re.search(r'\[([^\]]+)\]', content)  # 匹配方括号内的所有内容
        if match:
            inner = match.group(1)  # 得到 "1, 3"
            steps = [int(x.strip()) for x in inner.split(',')]
        else:
            steps = []
        return content, [int(s) for s in steps]
    except Exception as e:
        print(f"API Error: {e}")
        return None, []

def process_single_item(item):
    """处理单个数据项：解析 -> 筛选 -> 更新 Loss [cite: 161, 162]"""
    trajectory_text = parse_trajectory_to_text(item)
    response_content, critical_indices = get_critical_steps_from_gpt(trajectory_text)
    item["critical_steps"] = critical_indices
    item["critical_response"] = response_content
    item["critical_indices"] = []
    # 更新原始数据的 Loss 字段
    # 注意：conversations[2, 4, 6...] 是 human 观察，[3, 5, 7...] 是 gpt 响应
    # ATLAS 仅在关键步骤的 gpt 响应上计算 loss 
    current_step = 1
    for i in range(2, len(item["messages"])):
        if item["messages"][i]["role"] == "assistant":
            # 如果当前步数在关键步骤列表中，则 loss=True
            if current_step in critical_indices:
                item["critical_indices"].append(i)
            current_step += 1
            
    return item

def parallel_atlas_processing(data_list):
    """并行处理入口"""
    updated_data = []
    print(f"Starting parallel processing with {MAX_WORKERS} workers...")
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 提交所有任务
        future_to_item = {executor.submit(process_single_item, item): i for i, item in enumerate(data_list)}
        
        with tqdm(total=len(data_list), desc="Processing", unit="item") as pbar:
            for future in as_completed(future_to_item):
                try:
                    result = future.result()
                    updated_data.append(result)
                except Exception as e:
                    print(f"Item failed: {e}")
                finally:
                    pbar.update(1)
                
    return updated_data


# --- 使用示例 ---
if __name__ == "__main__":
    import os
    # 假设你的数据是一个包含多个轨迹的列表
    root_dir = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/data/agent_trajl-sft"
    task_name = ["babyai_train", "alfworld_train", "textcraft_train", "sciworld_train"]
    for task in task_name:
        print(f"Processing {task}...")
        data_path = os.path.join(root_dir, f"{task}.json")
        with open(data_path, 'r', encoding='utf-8') as f:
            datasets = json.load(f)
        # 执行并行筛选
        my_dataset = datasets
        processed_dataset = parallel_atlas_processing(my_dataset)
        # 保存结果,假如不存在目录则创建
        output_path = "/data/szs/250010072/gwy/Agent-Distillation/Self-Distillation-main/data/agent_trajl-sft-critical"
        os.makedirs(os.path.join(output_path), exist_ok=True)
        with open(os.path.join(output_path, f"{task}.json"), "w") as f:
            json.dump(processed_dataset, f, indent=4)
