#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset Merger Script

This script merges all JSON files in a specified directory into a single JSON file.
It assumes each JSON file contains a list of items.

Usage:
    python dataset_meger.py --input_dir /path/to/input --output_file /path/to/output.json
"""

import argparse
import json
import os
import glob
from tqdm import tqdm

def merge_datasets(input_dir, output_file):
    """
    Merges all JSON files in the input directory into a single output file.
    """
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # Find all JSON files in the directory
    json_files = glob.glob(os.path.join(input_dir, "*.json"))
    
    # Exclude the output file if it's in the same directory to avoid recursion issues
    output_abs = os.path.abspath(output_file)
    json_files = [f for f in json_files if os.path.abspath(f) != output_abs]

    if not json_files:
        print(f"No JSON files found in '{input_dir}'.")
        return

    print(f"Found {len(json_files)} JSON files to merge.")
    
    merged_data = []
    total_samples = 0
    
    for file_path in tqdm(json_files, desc="Merging files"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            if isinstance(data, list):
                merged_data.extend(data)
                total_samples += len(data)
            else:
                print(f"Warning: File '{file_path}' does not contain a list. Skipping.")
                
        except json.JSONDecodeError:
            print(f"Error: Failed to decode JSON from '{file_path}'. Skipping.")
        except Exception as e:
            print(f"Error reading '{file_path}': {e}")

    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    print(f"Saving merged dataset with {total_samples} samples to '{output_file}'...")
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, indent=2, ensure_ascii=False)
        print("Merge complete successfully.")
    except Exception as e:
        print(f"Error saving output file: {e}")

def main():
    parser = argparse.ArgumentParser(description="Merge JSON dataset files.")
    parser.add_argument("--input_dir", type=str, default="Self-Distillation-main/data/agent_trajl-v3-filter0.3", 
                        help="Directory containing JSON files to merge")
    parser.add_argument("--output_file", type=str, default="Self-Distillation-main/data/agent_trajl-v3-filter0.3/train_data.json", 
                        help="Path to the output merged JSON file")
    
    args = parser.parse_args()
    
    merge_datasets(args.input_dir, args.output_file)

if __name__ == "__main__":
    main()
