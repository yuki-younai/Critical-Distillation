import json
import time
import statistics
from dataclasses import dataclass, field

import jsonlines
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

# # Patch vllm to handle "(deleted)" in libcudart path
# try:
#     import vllm.distributed.device_communicators.cuda_wrapper as cuda_wrapper
    
#     if not hasattr(cuda_wrapper, "_original_find_loaded_library"):
#         cuda_wrapper._original_find_loaded_library = cuda_wrapper.find_loaded_library
    
#     def patched_find_loaded_library(lib_name):
#         path = cuda_wrapper._original_find_loaded_library(lib_name)
#         if path and " (deleted)" in path:
#             print(f"Patching libcudart path: {path}")
#             path = path.replace(" (deleted)", "")
#         return path
        
#     cuda_wrapper.find_loaded_library = patched_find_loaded_library
# except ImportError:
#     pass

from vllm import LLM, SamplingParams

from agentenv.controller import (
    Agent,
    ChatGLM4Template,
    ChatMLTemplate,
    Evaluator,
    Llama2Template,
    Llama3Template,
)
from agentenv.envs import (
    AcademiaTask,
    AlfWorldTask,
    AlfWorldStateTask,
    BabyAITask,
    MazeTask,
    MovieTask,
    SearchQATask,
    SciworldTask,
    SheetTask,
    SqlGymTask,
    TextCraftTask,
    TodoTask,
    WeatherTask,
    WebarenaTask,
    WebshopTask,
    WordleTask,
)


@dataclass
class EvalArguments:
    model_path: str
    inference_file: str = field(metadata={"help": "Test dataset."})
    output_file: str
    task_name: str = field(
        default="webshop", metadata={"help": "Task name for evaluation"}
    )
    seed: int = field(default=42)

    # conversation rounds
    max_round: int = field(
        default=6,
        metadata={"help": "Interaction rounds between agents and environment"},
    )

    # environment parameters
    env_server_base: str = field(default=None)
    data_len: int = field(default=200)
    timeout: int = field(default=2400)
    chat_template: str = field(default="llama2")
    use_vllm: bool = field(default=False)
    action_format: str = field(default="default")
    temperature: float = field(default=0.0)
    top_p: float = field(default=0.95)
    repeat_num: int = field(default=3, metadata={"help": "Number of times to repeat the evaluation"})


def main(args):

    MODEL_PATH = args["model_path"]
    DATA_PATH = args["inference_file"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if args["use_vllm"]:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, trust_remote_code=True
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, device_map="auto", trust_remote_code=True
        ).eval()

    template_classes = {
        "chatglm4": ChatGLM4Template,
        "chatml": ChatMLTemplate,
        "llama2": Llama2Template,
        "llama3": Llama3Template,
    }
    chat_template = template_classes[args["chat_template"]]()

    # task_name - task dict
    task_classes = {
        "webshop": WebshopTask,
        "alfworld": AlfWorldTask,
        "alfworld_state": AlfWorldStateTask,
        "babyai": BabyAITask,
        "sciworld": SciworldTask,
        "textcraft": TextCraftTask,
        "webarena": WebarenaTask,
        "sqlgym": SqlGymTask,
        "maze": MazeTask,
        "wordle": WordleTask,
        "weather": WeatherTask,
        "todo": TodoTask,
        "movie": MovieTask,
        "sheet": SheetTask,
        "academia": AcademiaTask,
        "searchqa": SearchQATask,
    }

    # select task according to the name
    task_class = task_classes.get(args["task_name"].lower(), None)
    if task_class is None:
        raise ValueError(f"Unsupported task name: {args.task_name}")

    # set environment parameters
    assert args["action_format"] in ("react", "function_calling", "code_as_action")
    env_args = {
        "env_server_base": args["env_server_base"],
        "data_len": args["data_len"],
        "timeout": args["timeout"],
        "action_format": args["action_format"],
    }

    # set env client
    evaluator = Evaluator(
        Agent(
            model,
            tokenizer,
            inference_engine="vllm" if args["use_vllm"] else "default",
            chat_template=chat_template,
        ),
        [task_class(client_args=env_args, n_clients=1)],
    )

    with open(DATA_PATH, "r") as file:
        test_data = json.load(file)

    data_idxs = [int(item["item_id"].split("_")[-1]) for item in test_data]

    all_scores = []
    all_successes = []
    repeat_num = args.get("repeat_num", 3)
    start_time = time.time()

    for run_i in range(repeat_num):
        print(f"\n[Run {run_i + 1}/{repeat_num}] Starting evaluation...")
        total_score = 0.0
        total_success = 0.0
        
        for data_idx in tqdm(data_idxs, total=len(data_idxs), desc=f"[Evaluation Loop Run {run_i + 1}]"):
            exps = evaluator.eval(
                generation_config=GenerationConfig(
                    temperature=args["temperature"],
                    top_p=args["top_p"],
                    max_length=4096,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=(
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.unk_token_id
                    ),
                ),
                max_rounds=args["max_round"],
                idxs=[data_idx],
            )
            total_score += exps.score
            total_success += exps.success

            cur_experiences = exps.experiences
            # write inference results to file
            with jsonlines.open(args["output_file"], mode="a") as f:
                for exp in cur_experiences:
                    conversation = exp.conversation
                    cur_reward = exp.reward
                    cur_success = 1 if exp.reward == 1 else 0
                    item_id = f"{args['task_name']}_{data_idx}"
                    f.write(
                        {
                            "conversations": conversation,
                            "item_id": item_id,
                            "reward": cur_reward,
                            "success": cur_success,
                        }
                    )
        
        run_score = total_score / len(data_idxs)
        run_success = total_success / len(data_idxs)
        all_scores.append(run_score)
        all_successes.append(run_success)
        print(f"Run {run_i + 1} - Score: {run_score}, Success: {run_success}")

    process_time = time.time() - start_time

    avg_score = statistics.mean(all_scores)
    std_score = statistics.stdev(all_scores) if len(all_scores) > 1 else 0.0
    avg_success = statistics.mean(all_successes)
    std_success = statistics.stdev(all_successes) if len(all_successes) > 1 else 0.0

    print("\n\n==== EVALUATION SUMMARY ====\n")
    print(f"Scores per run: {all_scores}")
    print(f"Successes per run: {all_successes}")
    print(f"Final Score: {avg_score:.4f} ± {std_score:.4f}")
    print(f"Final Success: {avg_success:.4f} ± {std_success:.4f}")
    print(f"Total Time: {process_time:.2f} seconds")

    # Write final score to txt file
    output_path = args["output_file"]
    if output_path.endswith(".jsonl"):
        txt_output_path = output_path[:-6] + ".txt"
    else:
        txt_output_path = output_path + ".txt"
    
    with open(txt_output_path, "w") as f:
        f.write(f"Scores per run: {all_scores}\n")
        f.write(f"Successes per run: {all_successes}\n")
        f.write(f"Final Score: {avg_score:.4f} ± {std_score:.4f}\n")
        f.write(f"Final Success: {avg_success:.4f} ± {std_success:.4f}\n")
        f.write(f"Total Time: {process_time:.2f} seconds\n")


if __name__ == "__main__":
    parser = transformers.HfArgumentParser(EvalArguments)
    (args,) = parser.parse_args_into_dataclasses()
    args = vars(args)
    print(args)
    print(json.dumps(args, indent=2, ensure_ascii=False))
    main(args)
