import os
import sys
import json

# Add current directory to path so we can import agentenv_alfworld
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agentenv_alfworld.env_wrapper import ALFWorld_Wrapper

def get_initial_observation():
    # Setup paths
    base_path = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(base_path, "configs", "base_config.yaml")
    data_path = os.environ.get("ALFWORLD_DATA", os.path.expanduser("~/.cache/alfworld"))
    
    print(f"Loading ALFWorld Wrapper...")
    try:
        wrapper = ALFWorld_Wrapper(config_path=config_path, data_path=data_path)
    except Exception as e:
        print(f"Failed to initialize wrapper: {e}")
        return

    # Create an environment instance
    print("Creating environment instance...")
    create_payload = wrapper.create()
    if "error" in create_payload:
        print(f"Error creating env: {create_payload['error']}")
        return
    
    env_id = create_payload["id"]
    print(f"Created environment with ID: {env_id}")

    # We want to load game index 0 (which is look_at_obj_in_light-AlarmClock-None-DeskLamp-301)
    # as verified in the previous step.
    game_idx = 0 
    task_type = "look_at_obj_in_light-AlarmClock-None-DeskLamp-301"
    
    print(f"Resetting environment with game index {game_idx} (Task: {task_type})...")
    
    # reset(self, idx: int, game: int, world_type: str)
    reset_payload = wrapper.reset(idx=env_id, game=game_idx, world_type="Text")
    
    if "error" in reset_payload:
        print(f"Error resetting env: {reset_payload['error']}")
    else:
        print("\n" + "="*50)
        print("INITIAL OBSERVATION (INPUT):")
        print("="*50)
        print(reset_payload.get("observation"))
        print("\n" + "="*50)
        print("AVAILABLE ACTIONS:")
        print("="*50)
        print(reset_payload.get("available_actions"))
        print("="*50)
        print(f"Task Type from payload: {reset_payload.get('task_type')}")

if __name__ == "__main__":
    get_initial_observation()
