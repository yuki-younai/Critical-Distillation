import sys
import json
from agentenv.envs import AlfWorldTask

# Configuration matching run_alfworld_eval.sh
ENV_SERVER_BASE = "http://127.0.0.1:36001"

def main():

    game_idx = "look_at_obj_in_light-AlarmClock-None-DeskLamp-301_trial_T20190907_174127_043461"
    game_idx = "alfworld_304"
    game_idx = int(game_idx.split("_")[-1]) 
    print(f"Targeting Game Index: {game_idx}")
    print(f"Connecting to AlfWorld server at {ENV_SERVER_BASE}...")

    # Define environment arguments as expected by AlfWorldTask/AlfWorldEnvClient
    env_args = {
        "env_server_base": ENV_SERVER_BASE,
        "data_len": 200,  # Default value, required by constructor but not critical for single reset
        "timeout": 300,
        "action_format": "react",
    }

    try:
        # Initialize the Task which sets up the Client
        # This implicitly handles the creation/connection to the environment session
        task = AlfWorldTask(client_args=env_args, n_clients=1)
        client = task.clients[0]
        
        print(f"Session initialized via AlfWorldTask.")
        
        # Reset the environment
        print(f"Resetting environment for game {game_idx}...")
        reset_result = client.reset(game=game_idx, world_type="Text")
        
        print("\n" + "="*20 + " Reset Result " + "="*20)
        
        observation = reset_result.get("observation", "")
        available_actions = reset_result.get("available_actions", [])
        
        print("\n--- Observation ---")
        print(observation)
        print("\n--- Available Actions ---")
        for action in available_actions:
            print(f"- {action}")
            
    except Exception as e:
        print(f"Error interacting with environment: {e}")
        print("Make sure the AlfWorld server is running.")

if __name__ == "__main__":
    main()
