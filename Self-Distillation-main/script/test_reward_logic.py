
import json
import re

# Mocking the functions from tooluse_reward.py for testing

def parse_model_output(output_str):
    action_pattern = r"Action:\s*(.+)"
    action_input_pattern = r"Action Input:\s*(.+)"
    
    action_match = re.search(action_pattern, output_str)
    action_input_match = re.search(action_input_pattern, output_str, re.DOTALL)
    
    action = None
    action_input = None
    
    if action_match:
        action = action_match.group(1).strip()
        
    if action_input_match:
        action_input_str = action_input_match.group(1).strip()
        try:
            start_idx = action_input_str.find('{')
            end_idx = action_input_str.rfind('}')
            if start_idx != -1 and end_idx != -1:
                json_str = action_input_str[start_idx:end_idx+1]
                action_input = json.loads(json_str)
            else:
                if action_input_str == "{}":
                     action_input = {}
                else:
                     try:
                        action_input = json.loads(action_input_str)
                     except:
                        action_input = action_input_str
        except json.JSONDecodeError:
            action_input = action_input_str

    return action, action_input

def clean_json_input(input_data):
    """
    Parses input into a dictionary and removes keys with empty values.
    Returns the cleaned dictionary or the original data if not a dict.
    """
    data = input_data
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except:
            pass
            
    if isinstance(data, dict):
        return {k: v for k, v in data.items() if v not in ["", None]}
    
    return data

# Test Case
gt_item = {
    "Action": "searchAxolotlImages",
    "Action_Input": "{\"color\": \"albino\", \"gender\": \"\", \"size\": \"\", \"page\": 1}"
}

model_output = "Action: searchAxolotlImages, Action Input: {'color': 'albino', 'page': 1}" 
# Note: The user example has single quotes in Action Input which is not valid JSON, 
# but parse_model_output might fail to parse it as JSON and return it as string.
# Let's see how parse_model_output handles it.
# Actually, the user provided example: "Action: searchAxolotlImages, Action Input: {'color': 'albino', 'page': 1}"
# If the model actually output single quotes, json.loads will fail.
# Let's check if the model output in the file uses double quotes.
# File line 125: "Action Input: {\"color\": \"albino\", \"page\": 1}" -> Double quotes.
# So the user probably just typed single quotes in the prompt description or the model output used single quotes (Python dict repr).
# But typically models output JSON with double quotes if instructed.
# Let's assume double quotes for the "valid" case first.

model_output_valid = 'Action: searchAxolotlImages\nAction Input: {"color": "albino", "page": 1}'

pred_action, pred_input = parse_model_output(model_output_valid)
gt_action = gt_item['Action']
gt_input = gt_item['Action_Input']

print(f"Pred Action: {pred_action}")
print(f"Pred Input: {pred_input}")
print(f"GT Input: {gt_input}")

clean_pred = clean_json_input(pred_input)
clean_gt = clean_json_input(gt_input)

print(f"Clean Pred: {clean_pred}")
print(f"Clean GT: {clean_gt}")

print(f"Match: {clean_pred == clean_gt}")

# Test with single quotes if that's what user meant
model_output_single = "Action: searchAxolotlImages\nAction Input: {'color': 'albino', 'page': 1}"
pred_action_s, pred_input_s = parse_model_output(model_output_single)
print(f"Pred Input (single quotes): {pred_input_s}") 
# This will likely be a string "{'color': 'albino', 'page': 1}"
# clean_json_input will fail to parse this as JSON because of single quotes.
# So it will return the string.
# clean_gt is a dict.
# String != Dict.
# So strict JSON is required for this logic to work, OR we need to handle python-eval for dicts (dangerous) or demjson/ast.literal_eval.
# But usually the system prompts for JSON.
