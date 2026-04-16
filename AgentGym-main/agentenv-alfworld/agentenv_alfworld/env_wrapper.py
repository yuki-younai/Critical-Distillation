import os
import json
import threading
import pickle
import copy
from .environment import SingleAlfredTWEnv
from .utils import load_config, process_ob


class ALFWorld_Wrapper:
    def __init__(self, **kwargs):
        # load data_path
        self.data_path = kwargs.get("data_path", None)
        if self.data_path is None:
            raise Exception("missing parameter data_path")
        os.environ["ALFWORLD_DATA"] = self.data_path

        # load config for alfworld benchmark
        self.config_path = kwargs.get("config_path", None)
        if self.config_path is None:
            raise Exception("missing parameter config_path")
        self.config = load_config(self.config_path)

        self._max_id = 0
        self.ls = []
        self.env = {}  # dict[id, env_item]
        self.env_init = {}  # dict[id, env_item]
        self.info = {}  # dict[id, env_info]
        self.games = []  # list[game_file]
        self._lock = threading.Lock()
        
        train_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "train"
        )
        test_games_root = os.path.join(
            os.environ["ALFWORLD_DATA"], "json_2.1.1", "valid_train"
        )

        train_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_train.json",
        )
        test_mapping_file = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "..",
            "configs",
            "mappings_test.json",
        )

        with open(train_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        train_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

        with open(test_mapping_file, "r") as f:
            mappings = json.load(f)
            for mapping in mappings:
                self.games.append(
                    os.path.join(
                        test_games_root,
                        mapping["task_type"],
                        mapping["task_id"],
                        "game.tw-pddl",
                    )
                )

    def create(self):
        try:
            # TODO extend to other kinds of environments
            with self._lock:
                idx = self._max_id
                self._max_id += 1
            self.env[idx] = SingleAlfredTWEnv(self.config)
            self.info[idx] = {"done": False, "reward": 0, "deleted": False}
            print(f"-------Env {idx} created--------")
            self.ls.append(idx)
            payload = {"id": idx}
        except Exception as e:
            payload = {"error": f"{e}"}
        return payload
    
    def __del__(self):
        for idx in self.ls:
            self.env_init[idx].close()
            print(f"-------Env {idx} closed--------")

    def step(self, idx: int, action: str):
        try:
            self._check_id(idx)
            ob, _, done, info = self.env_init[idx].step([action])
            ob, reward, done = process_ob(ob[0]), float(info["won"][0]), done[0]
            available_actions = info.get("admissible_commands", [[]])[0]
            payload = {
                "observation": ob,
                "reward": reward,
                "available_actions": available_actions,
                "done": done,
            }
            self.info[idx].update(payload)
        except Exception as e:
            print("Error id: ", idx)
            payload = {"error": f"{e}"}
        return payload

    def reset(self, idx: int, game: int, world_type: str):
        if world_type not in ["Text", "Embody", "Hybrid"]:
            return {"error": 'world_type must be one of "Text", "Embody" and "Hybrid"'}
        try:
            self._check_id(idx, True)
            self.env[idx].game_files = [self.games[game]]
            self.env[idx].num_games = 1
            self.env_init[idx] = self.env[idx].init_env(batch_size=1)
            ob, info = self.env_init[idx].reset()
            ob = "\n".join(ob[0].split("\n\n")[1:])
            available_actions = info.get("admissible_commands", [[]])[0]
            payload = {
                "id": idx,
                "observation": ob,
                "available_actions": available_actions,
                "task_type": "/".join(info["extra.gamefile"][0].split("/")[-3:-1]),
            }
            self.info[idx] = {
                "world_type": world_type,
                "game": game,
                "observation": ob,
                "available_actions": available_actions,
                "done": False,
                "reward": 0,
                "deleted": False,
            }
        except Exception as e:
            payload = {"error": str(e)}
        return payload

    def get_observation(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["observation"]
        except Exception as e:
            return {"error": str(e)}

    def get_available_actions(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]["available_actions"]
        except Exception as e:
            return {"error": str(e)}

    def get_detailed_info(self, idx: int):
        try:
            self._check_id(idx)
            return self.info[idx]
        except Exception as e:
            return {"error": str(e)}

    def _check_id(self, idx: int, is_reset: bool = False):
        if idx not in self.info:
            raise NameError(f"The id {idx} is not valid.")
        if self.info[idx]["deleted"]:
            raise NameError(f"The task with environment {idx} has been deleted.")
        if not is_reset and self.info[idx]["done"]:
            print("is reset", is_reset)
            print("done", self.info[idx]["done"])
            raise NameError(f"The task with environment {idx} has finished.")

    def clone(self, source_id: int):
        """
        克隆环境状态
        创建一个新的环境实例，复制源环境的完整状态
        """
        try:
            self._check_id(source_id)
            source_env = self.env_init[source_id]
            source_info = self.info[source_id]

            with self._lock:
                new_id = self._max_id
                self._max_id += 1

            # 创建新的环境实例
            self.env[new_id] = SingleAlfredTWEnv(self.config)
            self.env[new_id].game_files = source_env.game_files
            self.env[new_id].num_games = source_env.num_games

            # 初始化环境
            self.env_init[new_id] = self.env[new_id].init_env(batch_size=1)

            # 复制游戏状态 - 使用pickle深拷贝内部状态
            try:
                # 尝试保存和加载TextWorld状态
                if hasattr(source_env, 'envs') and source_env.envs:
                    source_tw_env = source_env.envs[0]  # 获取TextWorld环境
                    new_tw_env = self.env_init[new_id].envs[0]

                    # 使用pickle序列化/反序列化状态
                    state = pickle.dumps(source_tw_env._state)
                    new_tw_env._state = pickle.loads(state)

                    # 复制其他必要属性
                    if hasattr(source_tw_env, '_game'):
                        new_tw_env._game = source_tw_env._game
                    if hasattr(source_tw_env, '_last_action'):
                        new_tw_env._last_action = source_tw_env._last_action
                    if hasattr(source_tw_env, '_previous_state'):
                        new_tw_env._previous_state = pickle.loads(pickle.dumps(source_tw_env._previous_state))
            except Exception as e:
                print(f"Warning: State cloning via pickle failed: {e}, falling back to observation reset")
                # 回退方案：重置环境到相同游戏，使用观察作为状态
                game_idx = source_info.get("game", 0)
                ob, info = self.env_init[new_id].reset()

            # 复制环境信息
            self.info[new_id] = copy.deepcopy(source_info)
            self.info[new_id]["done"] = False  # 新环境标记为未完成
            self.info[new_id]["id"] = new_id

            print(f"-------Env {new_id} cloned from {source_id}--------")
            self.ls.append(new_id)

            return {"id": new_id, "success": True}
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"id": -1, "success": False, "error": str(e)}


os.environ["ALFWORLD_DATA"] = os.path.expanduser("~/.cache/alfworld")
server = ALFWorld_Wrapper(
    data_path=os.environ["ALFWORLD_DATA"],
    config_path=os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "configs", "base_config.yaml"
    ),
)
