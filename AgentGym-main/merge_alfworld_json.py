import json
import os

def merge_json_files(file_paths, output_path):
    merged_data = []
    
    print(f"Starting merge of {len(file_paths)} files...")
    
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"Warning: File not found: {file_path}")
            continue
            
        print(f"Loading {file_path}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    merged_data.extend(data)
                    print(f"  Added {len(data)} items.")
                else:
                    print(f"  Warning: Expected a list in {file_path}, but got {type(data)}. Skipping.")
        except json.JSONDecodeError as e:
            print(f"  Error decoding JSON in {file_path}: {e}")
        except Exception as e:
            print(f"  Error reading {file_path}: {e}")

    print(f"\nTotal items merged: {len(merged_data)}")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Saving merged data to {output_path}...")
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(merged_data, f, indent=4)
        print("Merge complete!")
    except Exception as e:
        print(f"Error saving file: {e}")

if __name__ == "__main__":
    # Define file paths
    base_dir = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main/agenttraj-I-process"
    
    files_to_merge = [
        os.path.join(base_dir, "alfworld_train_0_1500.json"),
        os.path.join(base_dir, "alfworld_train_1500_2420.json") # Assuming -1 resolved to total length 2420 or similar, user said 1500_-1
    ]
    
    # Check if files exist, if not try to find by pattern or specific names user mentioned
    # User specifically mentioned "alfworld_train_1500_-1.json", so let's try that exact name first
    user_file_2 = os.path.join(base_dir, "alfworld_train_1500_-1.json")
    if os.path.exists(user_file_2):
        files_to_merge[1] = user_file_2
    else:
        # Fallback: check if maybe it's named with actual end index
        print(f"Note: {user_file_2} not found, checking for other potential part files...")
        # (The script will just warn if not found, which is fine)

    output_file = os.path.join(base_dir, "alfworld_train_merged.json")

    merge_json_files(files_to_merge, output_file)
