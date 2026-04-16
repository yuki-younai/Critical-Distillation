
from evaluation.reward_function.tooluse_reward import compute_score_tooluse_eval

def test_tooluse_reward():
    # Test Case 1: Exact Match
    ground_truth = [{'Action': 'getRandomAxolotlImage', 'Action_Input': '{}'}]
    solution_str = """Thought: I need to use the tool.
Action: getRandomAxolotlImage
Action Input: {}"""
    
    result = compute_score_tooluse_eval("source", solution_str, ground_truth)
    print(f"Test 1 (Exact Match): {result}")
    assert result['score'] == 1.0
    assert result['acc'] == True

    # Test Case 2: Mismatch Action
    solution_str_wrong_action = """Thought: I need to use the tool.
Action: WrongAction
Action Input: {}"""
    result = compute_score_tooluse_eval("source", solution_str_wrong_action, ground_truth)
    print(f"Test 2 (Wrong Action): {result}")
    assert result['score'] == 0.0
    assert result['acc'] == False

    # Test Case 3: Mismatch Input
    solution_str_wrong_input = """Thought: I need to use the tool.
Action: getRandomAxolotlImage
Action Input: {"param": "value"}"""
    result = compute_score_tooluse_eval("source", solution_str_wrong_input, ground_truth)
    print(f"Test 3 (Wrong Input): {result}")
    assert result['score'] == 0.0
    assert result['acc'] == False

    # Test Case 4: JSON format difference (whitespace)
    solution_str_json_diff = """Thought: I need to use the tool.
Action: getRandomAxolotlImage
Action Input: {  }"""
    result = compute_score_tooluse_eval("source", solution_str_json_diff, ground_truth)
    print(f"Test 4 (JSON Whitespace): {result}")
    assert result['score'] == 1.0
    assert result['acc'] == True
    
    # Test Case 5: Complex JSON
    ground_truth_complex = [{'Action': 'search', 'Action_Input': '{"query": "test"}'}]
    solution_str_complex = """Action: search
Action Input: { "query":   "test" }"""
    result = compute_score_tooluse_eval("source", solution_str_complex, ground_truth_complex)
    print(f"Test 5 (Complex JSON): {result}")
    assert result['score'] == 1.0

    # Test Case 6: Malformed Output
    solution_str_malformed = "Some random text"
    result = compute_score_tooluse_eval("source", solution_str_malformed, ground_truth)
    print(f"Test 6 (Malformed): {result}")
    assert result['score'] == 0.0
    assert result['formatted'] == 0

    # Test Case 7: User provided complex case
    ground_truth_user = [{'Action': 'reportAbusiveIP', 'Action_Input': '{"ip": "192.168.1.100", "categories": ["brute-force", "DDoS"], "comment": "Multiple failed login attempts and DDoS attacks."}'}]
    solution_str_user = """Action: reportAbusiveIP
Action Input: {
  "ip": "192.168.1.100",
  "categories": ["brute-force", "DDoS"],
  "comment": "Multiple failed login attempts and DDoS attacks."
}"""
    result = compute_score_tooluse_eval("source", solution_str_user, ground_truth_user)
    print(f"Test 7 (User Case): {result}")
    assert result['score'] == 1.0

if __name__ == "__main__":
    try:
        test_tooluse_reward()
        print("All tests passed!")
    except AssertionError as e:
        print(f"Test failed: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
