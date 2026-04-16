
import json
import re
import ast

def parse_model_output(output_str):
    """
    Parses the model output to extract ALL Action and Action Input pairs.
    Expected format:
    Thought: ...
    Action: action_name
    Action Input: {"key": "value"}
    ...
    Action: action_name2
    Action Input: {"key2": "value2"}
    """
    actions = []
    
    # We will iterate through the string to find all occurrences
    # This is a simple state-machine-like parsing or iterative regex
    
    action_pattern = r"Action:\s*(.+?)(?:\n|$)"
    action_input_pattern = r"Action Input:\s*(.+?)(?:\n\n|\nAction:|$)"
    
    # Find all actions first with their positions
    action_matches = list(re.finditer(action_pattern, output_str))
    
    if not action_matches:
        return [], []
        
    found_actions = []
    found_inputs = []
    
    for i, match in enumerate(action_matches):
        action_name = match.group(1).strip()
        # Look for the corresponding Action Input after this Action
        start_pos = match.end()
        
        # Limit the search to the start of the next action or end of string
        next_action_start = action_matches[i+1].start() if i + 1 < len(action_matches) else len(output_str)
        
        chunk = output_str[start_pos:next_action_start]
        
        input_match = re.search(r"Action Input:\s*(.+)", chunk, re.DOTALL)
        
        action_input = None
        if input_match:
            action_input_str = input_match.group(1).strip()
            
            # Try to extract JSON object
            try:
                # Find the first { and last }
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
        
        if action_input is None:
             # If no input found, maybe it's just empty or failed parsing
             action_input = {}
             
        found_actions.append(action_name)
        found_inputs.append(action_input)

    return found_actions, found_inputs

def clean_json_input(input_data):
    """
    Parses input into a dictionary. 
    Does NOT remove empty keys anymore, to preserve structure for wildcard matching.
    """
    data = input_data
    if isinstance(data, str):
        # Try JSON first
        try:
            data = json.loads(data)
        except:
            # Try ast.literal_eval for single quotes
            try:
                data = ast.literal_eval(data)
            except:
                pass
            
    # Previously we removed empty values. Now we keep them.
    # if isinstance(data, dict):
    #     return {k: v for k, v in data.items() if v not in ["", None]}
    
    return data

def is_empty(val):
    return val in ["", None]

def match_inputs(pred_input, gt_input):
    """
    Matches prediction input against ground truth input.
    Rules:
    1. Pred can have keys that GT doesn't have (Extra attributes allowed).
    2. For keys present in GT:
       - Pred MUST have the key.
       - If GT value is EMPTY ("" or None), Pred value can be ANYTHING.
       - If GT value is NOT EMPTY, Pred value MUST match exactly.
    """
    # If not dicts, fallback to equality
    if not isinstance(pred_input, dict) or not isinstance(gt_input, dict):
        return pred_input == gt_input
        
    # Check each key in GT
    for k, gt_v in gt_input.items():
        if k not in pred_input:
            # GT requires a key that Pred doesn't have.
            return False
            
        pred_v = pred_input[k]
        
        # Check Value
        if is_empty(gt_v):
            # GT allows anything
            continue
        else:
            # GT requires specific value
            if pred_v != gt_v:
                return False
                
    return True

def normalize_json_input(input_data):
    """
    Normalizes the input data for comparison.
    If it's a dictionary, sort keys.
    If it's a string try to load as json.
    """
    if isinstance(input_data, str):
        try:
            return json.dumps(json.loads(input_data), sort_keys=True)
        except:
            return input_data.strip()
    elif isinstance(input_data, dict):
        return json.dumps(input_data, sort_keys=True)
    return str(input_data)

def compute_score_tooluse_eval(data_source, solution_str, ground_truth, extra_info=None, method='strict'):
    """
    Computes the score for tool use evaluation.
    
    Args:
        data_source: The source of the data.
        solution_str: The model's output string.
        ground_truth: The ground truth (list of dicts).
        extra_info: Extra info.
        method: Evaluation method.
        
    Returns:
        dict: {"score": float, "acc": bool, "pred": str, "formatted": int}
    """
    pred_actions, pred_inputs = parse_model_output(solution_str)
    
    # Construct prediction string for logging/return
    pred_str = ""
    for act, inp in zip(pred_actions, pred_inputs):
        pred_str += f"Action: {act}, Action Input: {inp}\n"
    pred_str = pred_str.strip()
    
    if not pred_actions:
        return {"score": 0.0, "acc": False, "pred": "None", "formatted": 0}

    # Normalize GT into a list of (Action, CleanedInput) tuples
    # GT is a list of dicts like [{"Action": "...", "Action_Input": "..."}]
    
    gt_tuples = []
    for gt_item in ground_truth:
        gt_a = gt_item.get('Action')
        gt_i = gt_item.get('Action_Input')
        # Handle [Optional] tag
        if gt_a and gt_a.startswith("[Optional]"):
            gt_a = gt_a.replace("[Optional]", "")
        gt_tuples.append((gt_a, clean_json_input(gt_i)))
        
    # Normalize Pred into a list of (Action, CleanedInput) tuples
    pred_tuples = []
    for pa, pi in zip(pred_actions, pred_inputs):
        pred_tuples.append((pa, clean_json_input(pi)))

    # Check if sets match (Relaxed for Tool Use: Intersection > 0)
    # 1. Strip [Optional] from GT (Done above)
    # 2. Allow Pred to have extra actions (Superset allowed)
    # 3. Allow GT to have missing actions IF at least one match is found?
    # User's request implies:
    # - If model output matches GT (even partially or with extras), it is correct.
    # - Case 1: GT=[A, Optional B], Pred=[B]. Result: Correct.
    # - Case 2: GT=[A], Pred=[A, C]. Result: Correct.
    # Logic: At least one Pred action must match a GT action (Name + Input).
    
    match_count = 0
    
    # Check each Pred against ALL GTs to see if it matches ANY valid GT
    # We want to know if the model did SOMETHING correct.
    
    for p_tuple in pred_tuples:
        p_act, p_inp = p_tuple
        
        # Check if this prediction matches ANY GT
        for g_act, g_inp in gt_tuples:
            if p_act == g_act:
                if match_inputs(p_inp, g_inp):
                    match_count += 1
                    # Once matched, should we consume GT? 
                    # If GT has duplicates, maybe. 
                    # But simplified: if we find at least one valid action, it's good.
                    break
        
        # If we just want ONE match to return 1.0
        if match_count > 0:
            break

    if not gt_tuples:
        # If no expected actions, then correct if no actions predicted
        is_correct = len(pred_tuples) == 0
    else:
        is_correct = match_count > 0
            
    score = 1.0 if is_correct else 0.0
    
    return {
        "score": score,
        "acc": is_correct,
        "pred": pred_str,
        "formatted": 1 if pred_actions else 0
    }
