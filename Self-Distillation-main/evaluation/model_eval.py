import json
import os
import torch
import sys
import time
import random
import argparse
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, HfArgumentParser, set_seed
from datasets import load_from_disk
from reward_function.math_reward import compute_score_math_eval as compute_math_score
from reward_function.math_reward import compute_score_mcq_eval as compute_mcq_score
from reward_function.coder1_reward import compute_score_code_eval as compute_code_score
from reward_function.tooluse_reward import compute_score_tooluse_eval as compute_tooluse_score
from utils.vllm_models import VLLM_models


def save_to_json(data, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

TASK2Reward={compute_math_score: ["amc23", "aime24", "math500", "minerva", "olympiad_bench", "gsm8k", "cmath", "aime25", "openr1-math220k"],
             compute_mcq_score: ["gpqa-d", "mmlu_pro", "supergpqa", "mmlu", "arc-c"],
             compute_code_score: ["humaneval", "humaneval_plus", "mbpp", "mbppplus", "leetcode2k"],
             compute_tooluse_score: ["tooluse"]
             }

def chose_config(model_name, task_name, template, tokenizer, use_best_config=False, enable_thinking=None):
    
    if template=="no_box":
        if task_name in ["leetcode2k", "humaneval", "humaneval_plus", "mbpp", "mbppplus", "ifeval"]:
            instrcution = " "
        else:
            instrcution="\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\n"
        apply_template = lambda x: x+instrcution
    elif template=="no":
        apply_template = lambda x: x
    elif template=="default":
        if task_name in ["leetcode2k", "humaneval", "humaneval_plus", "mbpp", "mbppplus", "ifeval", "tooluse"]:
            instrcution = " "
        else:
            instrcution="\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n\n"
        def apply_default_template(question):
            extra_kwargs = {}
            if enable_thinking is not None:
                extra_kwargs["enable_thinking"] = enable_thinking
            return tokenizer.apply_chat_template(
                [
                    {
                        "content": question + instrcution,
                        "role": "user",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                **extra_kwargs
            )
        apply_template = apply_default_template
    else:
        apply_template = apply_default_template

    for func, tasks in TASK2Reward.items():
        if task_name in tasks:
            return func, apply_template
        
    raise ValueError(f"!!!!!未找到与 '{task_name}' 匹配的奖励函数!!!!!")
    
    
def main(args):

    model = VLLM_models(model_name_or_path=args.model_path, device=0, gpu_memory_utilization=0.8, tensor_parallel_size=args.tensor_parallel_size)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    set_seed(seed=random.randint(0, 100))
    metric = {task: {"reward_avg": [], "reward_best": [], "length_avg": [], "length_max": []} for task in args.tasks}
    
    enable_thinking = None
    if args.enable_thinking is not None:
        if args.enable_thinking.lower() == 'true':
            enable_thinking = True
        elif args.enable_thinking.lower() == 'false':
            enable_thinking = False

    for i in range(args.repeat_num):
        for task_name, dataset in load_from_disk(args.dataset_name).items():
            if task_name not in args.tasks:
                continue
                
            ratio = 200/len(dataset)
            to_be_saved = []
            
            # Temporary metrics for this run
            run_metrics = {"reward_avg": [], "reward_best": [], "length_avg": [], "length_max": []}
            
            compute_score, apply_template = chose_config(args.model_path, task_name, args.template, tokenizer, use_best_config=False, enable_thinking=enable_thinking)    
            prompts = [data[0]['content'] for data in dataset["prompt"]]
            
            outputs = model.generate(prompts, apply_template, temperature=args.temperature, max_model_len=args.max_model_len, num_generation= args.num_generation)
            for k in range(len(outputs)):
                output = outputs[k]
                datasets_repeated = [dataset[k]] * model.sampling_params.n
                model_answers =  []
                rewards = []
                for data, model_output in zip(datasets_repeated, [o.text for o in output.outputs]):
                    result = compute_score(data_source=data["data_source"], solution_str=model_output, 
                                            ground_truth=data["reward_model"]["ground_truth"], extra_info=data["extra_info"])
                    model_answers.append(result.get("pred", ""))
                    rewards.append(int(result.get("score", 0)))
                
                run_metrics["reward_avg"].append(np.mean(rewards))
                run_metrics["reward_best"].append(np.max(rewards))
                run_metrics["length_avg"].append(np.mean([len(o.text) for o in output.outputs]))
                run_metrics["length_max"].append(np.max([len(o.text) for o in output.outputs]))
                if random.random()<ratio:
                    to_be_saved.append(
                        {
                            "task_name": task_name,
                            "prompt": output.prompt,
                            "gt": data["reward_model"]["ground_truth"],
                            "model_output": [o.text for o in output.outputs],
                            "model_answer": model_answers ,
                            "reward": [int(r) for r in rewards],
                        }
                    )
            save_to_json(to_be_saved, args.output_path+"/"+str(task_name)+"_num_gen"+str(args.num_generation)+f"_run{i}"+'.json')
            
            metric[task_name]["reward_avg"].append(np.mean(run_metrics["reward_avg"]))
            metric[task_name]["reward_best"].append(np.mean(run_metrics["reward_best"]))
            metric[task_name]["length_avg"].append(np.mean(run_metrics["length_avg"]))
            metric[task_name]["length_max"].append(np.mean(run_metrics["length_max"]))

    with open(args.output_path+"/"+'results.txt', 'w') as file:
        print("Task_name", "  repeat_num:", args.repeat_num, " num_generation:", args.num_generation)
        file.write(f"Task_name  repeat_num: {args.repeat_num}  num_generation: {args.num_generation}\n")
        for task_name in args.tasks:
            # Calculate mean and std over runs
            r_avg_mean = np.mean(metric[task_name]['reward_avg'])
            r_avg_std = np.std(metric[task_name]['reward_avg'])
            r_best_mean = np.mean(metric[task_name]['reward_best'])
            r_best_std = np.std(metric[task_name]['reward_best'])
            l_avg_mean = np.mean(metric[task_name]['length_avg'])
            l_avg_std = np.std(metric[task_name]['length_avg'])
            l_max_mean = np.mean(metric[task_name]['length_max'])
            l_max_std = np.std(metric[task_name]['length_max'])

            print(f"Task_name: {task_name} reward_avg: {r_avg_mean:.3f}±{r_avg_std:.3f} reward_best: {r_best_mean:.3f}±{r_best_std:.3f}")
            print(f"Task_name: {task_name} length_avg: {l_avg_mean:.3f}±{l_avg_std:.3f} length_max: {l_max_mean:.3f}±{l_max_std:.3f}")
            
            file.write(f"Task_name: {task_name} reward_avg: {r_avg_mean:.3f}±{r_avg_std:.3f}\n")
            file.write(f"Task_name: {task_name} reward_best: {r_best_mean:.3f}±{r_best_std:.3f}\n")
            file.write(f"Task_name: {task_name} length_avg: {l_avg_mean:.3f}±{l_avg_std:.3f}\n")
            file.write(f"Task_name: {task_name} length_max: {l_max_mean:.3f}±{l_max_std:.3f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Math_Eval')
    parser.add_argument("--model_path", type=str, default=None, help="Path to the model.")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save results.")
    parser.add_argument("--dataset_name", type=str, default=None, help="Dataset name or path.")
    parser.add_argument("--tasks", type=str, nargs='+', default=['aime24'], help="List of tasks to evaluate.")
    parser.add_argument("--template", type=str, default='qwen_math', help="Chat template type.")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature.")
    parser.add_argument("--num_generation", type=int, default=1, help="Number of generations per prompt.")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Number of GPUs for tensor parallelism.")
    parser.add_argument("--repeat_num", type=int, default=1, help="Number of times to repeat the evaluation.")
    parser.add_argument("--max_model_len", type=int, default=8196, help="Maximum model context length.")
    parser.add_argument("--enable_thinking", type=str, default=None, help="Enable thinking mode (True/False).")

    args = parser.parse_args()
    
    main(args)










