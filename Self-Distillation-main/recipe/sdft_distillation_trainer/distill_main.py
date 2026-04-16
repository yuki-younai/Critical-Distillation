from distil_trainer import DistilTrainer
from distil_config import DistilConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser
import torch
from datasets import Dataset, load_dataset, load_from_disk
from string import Template
import torch.distributed as dist
from dataclasses import dataclass, field
from typing import Optional
from trl import ModelConfig
# Patch vllm to handle "(deleted)" in libcudart path
try:
    import vllm.distributed.device_communicators.cuda_wrapper as cuda_wrapper
    
    if not hasattr(cuda_wrapper, "_original_find_loaded_library"):
        cuda_wrapper._original_find_loaded_library = cuda_wrapper.find_loaded_library
    
    def patched_find_loaded_library(lib_name):
        path = cuda_wrapper._original_find_loaded_library(lib_name)
        if path and " (deleted)" in path:
            print(f"Patching libcudart path: {path}")
            path = path.replace(" (deleted)", "")
        return path
        
    cuda_wrapper.find_loaded_library = patched_find_loaded_library
except ImportError:
    pass

@dataclass
class ScriptArguments:
    train_file: Optional[str] = field(default='data/tooluse_data/train_data.json', metadata={"help": "The training data file"})
    test_file: Optional[str] = field(default='data/tooluse_data/eval_data.json', metadata={"help": "The evaluation data file"})

def load_tooluse_dataset(train_path, test_path, tokenizer, max_prompt_length, seed=42) -> Dataset:
    """Load and prepare tooluse dataset with formatted prompts."""
    train_dataset = Dataset.from_json(train_path)
    test_dataset = Dataset.from_json(test_path)

    def format_example(example):

        teacher_prompt = Template("""
$orig_content

This is an example for a response to the question:
$output_text

Now answer with a response of your own, including the thinking process.
""")

        return {
            "prompt": [{"role": "user", "content": example['prompt']}],
            "teacher_prompt": [{"role": "user", "content": teacher_prompt.substitute(orig_content=example['prompt'], output_text='\n'.join(example['golden_response']))}],
        }
    
    train_dataset = train_dataset.map(format_example, remove_columns=train_dataset.column_names)
    
    # Filter out examples with prompts longer than max_prompt_length
    if max_prompt_length is not None:
        def filter_long_prompts(example):
            prompt_text = tokenizer.apply_chat_template(example['prompt'], tokenize=False)
            prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
            return len(prompt_tokens) <= max_prompt_length
            
        print(f"Filtering training dataset with max_prompt_length={max_prompt_length}...")
        original_size = len(train_dataset)
        train_dataset = train_dataset.filter(filter_long_prompts)
        print(f"Filtered training dataset: {original_size} -> {len(train_dataset)}")

    train_dataset = train_dataset.shuffle(seed=seed)
    return train_dataset


if __name__ == "__main__":
    parser = HfArgumentParser((ScriptArguments, DistilConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_into_dataclasses()

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
    )
    teacher_model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    if "tooluse" in script_args.train_file:
        train_dataset = load_tooluse_dataset(script_args.train_file, script_args.test_file, tokenizer, training_args.max_prompt_length, training_args.seed)
    else:
        train_dataset = load_dataset("json", data_files=script_args.train_file)['train']
        # Also filter generic datasets if max_prompt_length is set
        if training_args.max_prompt_length is not None:
            def filter_long_prompts_generic(example):
                if 'prompt' in example:
                    msgs = example['prompt']
                    if isinstance(msgs, str):
                        # If prompt is string, just tokenize it
                        prompt_text = msgs
                    else:
                        # If prompt is list of messages
                        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False)
                    
                    prompt_tokens = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
                    return len(prompt_tokens) <= training_args.max_prompt_length
                return True # Keep if no prompt field found (or handle differently)
            
            print(f"Filtering generic dataset with max_prompt_length={training_args.max_prompt_length}...")
            original_size = len(train_dataset)
            train_dataset = train_dataset.filter(filter_long_prompts_generic)
            print(f"Filtered generic dataset: {original_size} -> {len(train_dataset)}")

    trainer = DistilTrainer(
        model=model,
        ref_model=teacher_model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    
    try:
        trainer.train()
    finally:
        # Explicitly delete trainer to trigger any __del__ cleanup in vLLM or other components
        del trainer
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        # Ensure process group is destroyed to prevent resource leaks and warnings
        if dist.is_initialized():
            dist.destroy_process_group()
