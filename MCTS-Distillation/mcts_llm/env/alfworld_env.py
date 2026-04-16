"""
AlfWorld环境封装
基于AgentGym的AlfWorld环境，使用REACT格式的系统提示词
"""

import sys
import os
import json
import copy
import re
import requests
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

from .base_env import BaseEnvWrapper, EpisodeResult, EnvConfig

# 添加AgentGym到路径
AGENTGYM_PATH = "/data/szs/250010072/gwy/Agent-Distillation/AgentGym-main"
sys.path.insert(0, os.path.join(AGENTGYM_PATH, "agentenv"))


def get_default_mappings_file() -> str:
    """获取默认mappings文件路径"""
    return f"{AGENTGYM_PATH}/agentenv-alfworld/configs/mappings_train.json"


def get_default_dataset_file() -> str:
    """获取默认数据集文件路径"""
    return f"{AGENTGYM_PATH}/agenttraj-v3/alfworld_train.json"


@dataclass
class AlfWorldConfig(EnvConfig):
    """AlfWorld环境配置"""
    name: str = "alfworld"
    env_server_base: str = "http://127.0.0.1:36003"
    data_len: int = 200
    timeout: int = 300
    mapping_file: str = field(default_factory=get_default_mappings_file)
    dataset_file: str = field(default_factory=get_default_dataset_file)
    max_steps: int = 50


class AlfWorldEnvWrapper(BaseEnvWrapper):
    """
    AlfWorld环境封装类

    使用AgentGym的REACT格式系统提示词
    """

    # REACT格式的系统提示词（参考AgentGym实现）
    CONVERSATION_START = [
        {
            "role": "system",
            "content": "Interact with a household to solve a task. Imagine you are an intelligent agent in a household environment and your target is to perform actions to complete the task goal. At the beginning of your interactions, you will be given the detailed description of the current environment and your goal to accomplish. For each of your turn, you will be given a list of actions which you can choose one to perform in this turn. You should choose from two actions: \"THOUGHT\" or \"ACTION\". If you choose \"THOUGHT\", you should first think about the current condition and plan for your future actions, and then output your action in this turn. Your output must strictly follow this format:\"Thought:\nyour thoughts.\n\nAction:\nyour next action\"; If you choose \"ACTION\", you should directly output the action in this turn. Your output must strictly follow this format:\"Action:\nyour next action\". After your each turn, the environment will give you immediate feedback based on which you plan your next few steps. if the envrionment output \"Nothing happened\", that means the previous action is invalid and you should try more options.\n Reminder: \n1. the action must be chosen from the given available actions. Any actions except provided available actions will be regarded as illegal. \n2. Think when necessary, try to act directly more in the process."
        },
        {
            "role": "assistant",
            "content": "OK. I'll follow your instructions and try my best to solve the task."
        },
    ]

    def __init__(self, config: AlfWorldConfig = None):
        super().__init__(config or AlfWorldConfig())
        self.task = None
        self.client = None
        self.mappings = None
        self.current_game_idx = None
        self.step_count = 0
        self._state_history = []
        self._messages_history = []

    def get_conversation_start(self, initial_obs: str) -> List[Dict[str, str]]:
        """
        获取初始对话历史
        与 AgentGym _generate_experience_one 保持一致:
        - user: CONVERSATION_START[0]["content"] (系统提示)
        - assistant: CONVERSATION_START[1]["content"] (OK)
        - user: initial_obs (包含任务描述和可用动作的观察)
        """
        messages = [
            {
                "role": "user",
                "content": self.CONVERSATION_START[0]["content"]
            },
            {
                "role": "assistant",
                "content": self.CONVERSATION_START[1]["content"]
            },
            {
                "role": "user",
                "content": initial_obs
            }
        ]

        return messages

    def initialize(self) -> bool:
        """初始化环境"""
        try:
            from agentenv.envs import AlfWorldTask

            # 加载mappings
            self.mappings = self._load_mappings()

            # 创建客户端 (固定使用react模式)
            env_args = {
                "env_server_base": self.config.env_server_base,
                "data_len": self.config.data_len,
                "timeout": self.config.timeout,
                "action_format": "react",
            }

            self.task = AlfWorldTask(client_args=env_args, n_clients=1)
            self.client = self.task.clients[0]
            self._initialized = True
            return True

        except Exception as e:
            print(f"[-] AlfWorld环境初始化失败: {e}")
            return False

    def _load_mappings(self) -> List[Dict]:
        """加载任务映射文件"""
        if not os.path.exists(self.config.mapping_file):
            raise FileNotFoundError(f"Mapping文件不存在: {self.config.mapping_file}")

        with open(self.config.mapping_file, 'r') as f:
            return json.load(f)

    def task_id_to_game_idx(self, task_id: str) -> int:
        """
        从task_id获取游戏索引

        Args:
            task_id: 任务ID，格式 "{task_type}_trial_{trial_id}"

        Returns:
            game_idx: 游戏索引，未找到返回-1
        """
        split_marker = "_trial_"
        if split_marker not in task_id:
            return -1

        parts = task_id.split(split_marker)
        task_type = parts[0]
        trial_id = "trial_" + parts[1]

        for idx, item in enumerate(self.mappings):
            if item.get("task_type") == task_type and item.get("task_id") == trial_id:
                return idx

        return -1

    def reset(self, task_id: str, world_type: str = "Text") -> str:
        """
        重置环境

        Args:
            task_id: 任务ID或游戏索引（数字字符串）
            world_type: 世界类型 ("Text" 或 "Vision")

        Returns:
            observation: 初始观察
        """
        if not self._initialized:
            raise RuntimeError("Environment not initialized. Call initialize() first.")

        # 解析task_id
        if task_id.isdigit():
            game_idx = int(task_id)
        else:
            game_idx = self.task_id_to_game_idx(task_id)
            if game_idx == -1:
                raise ValueError(f"无法找到task_id对应的游戏: {task_id}")

        self.current_game_idx = game_idx
        self.step_count = 0
        self._state_history = []
        self._messages_history = []
        self.current_task_id = task_id

        # 获取任务描述
        if game_idx < len(self.mappings):
            task_type = self.mappings[game_idx].get("task_type", "")
            self.task_description = self._generate_task_description(task_type)

        reset_result = self.client.reset(game=game_idx, world_type=world_type)
        if reset_result is None:
            raise RuntimeError(f"环境reset失败: game_idx={game_idx}")

        self.current_obs = self.client.observe()

        # 记录初始状态到历史（动作None表示初始状态）
        self._state_history.append((
            self.current_game_idx,
            self.current_obs,
            None,  # 初始状态没有动作
            0.0,   # 没有奖励
            False  # 没有结束
        ))

        # 初始化messages历史（与AgentGym一致，initial_obs已包含任务描述和可用动作）
        self._messages_history = self.get_conversation_start(self.current_obs)

        return self.current_obs

    def _generate_task_description(self, task_type: str) -> str:
        """从task_type生成任务描述"""
        # 解析task_type格式，例如: "pick_cool_then_place_in_recep-Apple-None-SinkBasin-11"
        parts = task_type.split('-')
        if len(parts) >= 2:
            action = parts[0].replace('_', ' ')
            obj = parts[1]
            return f"{action} the {obj}"
        return task_type

    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        """
        执行动作

        Args:
            action: 动作字符串（已解析）

        Returns:
            observation: 新观察
            reward: 奖励
            done: 是否结束
            info: 额外信息
        """
        if not self._initialized:
            raise RuntimeError("Environment not initialized. Call initialize() first.")

        # 保存原始动作（不带前缀）用于历史记录
        raw_action = action

        # 确保action格式正确（添加Action:前缀）
        if not action.startswith("Action:"):
            action = f"Action: {action}"

        self.step_count += 1

        # 执行动作
        step_output = self.client.step(action)
        # 获取新观察
        self.current_obs = step_output.state
        
        # 获取新状态
        self.current_state = self.client.observe()
        self.current_obs = self.current_state
        
        # 记录状态历史（保存原始动作，不带前缀）
        self._state_history.append((
            self.current_game_idx,
            self.current_obs,
            raw_action,  # 保存原始动作，方便重放
            step_output.reward,
            step_output.done
        ))

        info = {
            "step_count": self.step_count,
            "game_idx": self.current_game_idx,
        }

        return self.current_obs, step_output.reward, step_output.done, info

    def parse_action(self, text: str) -> str:
        """
        解析LLM生成的文本为可执行动作

        REACT格式解析：
        - 提取 "Action: xxx" 或 "action: xxx" 部分
        - 返回 xxx

        Args:
            text: LLM生成的原始文本

        Returns:
            解析后的动作字符串

        Raises:
            ValueError: 如果解析失败
        """
        if text is None:
            raise ValueError("无法从空文本中解析动作")
        # 清理文本
        text = text.strip()

        # 尝试匹配 Action: xxx 格式
        action_match = re.search(r'[Aa]ction:\s*(.+?)(?:\n|$)', text)
        if action_match:
            action = action_match.group(1).strip()
            return action

        # 尝试匹配 Thought: ... Action: xxx 格式（取最后一个Action）
        lines = text.split('\n')
        for line in reversed(lines):
            line = line.strip()
            if line.lower().startswith('action:'):
                action = line[7:].strip()
                if action:
                    return action

        # 如果没有明确的Action标记，假设整行是一个动作
        text = text.strip()
        if text:
            # 移除可能的引号
            text = text.strip('"\'')
            return text

        raise ValueError(f"无法从文本中解析动作: {text[:100]}...")

    def get_available_actions(self, observation: str) -> List[str]:
        """
        从观察中提取可用动作列表

        AlfWorld的观察格式包含 "AVAILABLE ACTIONS: action1,action2,..."
        """
        # 尝试从observation中解析
        match = re.search(r'AVAILABLE ACTIONS:\s*([^\n]+)', observation)
        if match:
            actions_str = match.group(1)
            return [a.strip() for a in actions_str.split(',') if a.strip()]

        # 默认动作
        return ["look", "inventory"]

    def clone(self) -> 'AlfWorldEnvWrapper':
        """
        克隆环境状态 - 使用服务器端状态克隆

        通过调用服务器端的/clone接口，实现真正的状态克隆
        """
        cloned = AlfWorldEnvWrapper(self.config)

        if not self._initialized:
            return cloned

        try:
            # 获取当前环境的client ID
            source_client = self.client
            source_id = source_client.env_id

            # 调用服务器端clone接口
            response = requests.post(
                f"{self.config.env_server_base}/clone",
                json={"source_id": source_id},
                timeout=self.config.timeout
            )

            if response.status_code == 200:
                result = response.json()
                if result.get("success"):
                    new_id = result.get("id")

                    # 初始化新环境包装器
                    if not cloned.initialize():
                        raise RuntimeError("Failed to initialize cloned environment")

                    # 关闭默认创建的client，使用clone的client
                    # 我们需要修改client的env_id为新的id
                    cloned.client.env_id = new_id

                    # 复制当前环境状态到新环境
                    cloned.current_game_idx = self.current_game_idx
                    cloned.current_obs = self.current_obs
                    cloned.step_count = self.step_count
                    cloned.current_task_id = self.current_task_id
                    cloned.task_description = self.task_description

                    # 复制历史状态（用于可能的后续克隆）
                    cloned._state_history = copy.deepcopy(self._state_history)
                    cloned._messages_history = copy.deepcopy(self._messages_history)

                    return cloned
                else:
                    error_msg = result.get("error", "Unknown error")
                    raise RuntimeError(f"Server clone failed: {error_msg}")
            else:
                raise RuntimeError(f"Clone request failed: HTTP {response.status_code}")

        except Exception as e:
            print(f"[Warning] Server-side clone failed: {e}, falling back to replay method")
            # 回退到原来的重放方法
            return self._clone_by_replay()

    def _clone_by_replay(self) -> 'AlfWorldEnvWrapper':
        """
        通过重放历史动作克隆环境（旧方法，作为回退）
        """
        cloned = AlfWorldEnvWrapper(self.config)

        if not self._initialized:
            return cloned

        if not cloned.initialize():
            raise RuntimeError("Failed to initialize cloned environment")

        # 重放历史状态
        if self._state_history:
            first_state = self._state_history[0]
            cloned.reset(str(first_state[0]))

            for _, _, action, _, _ in self._state_history:
                if action:
                    cloned.step(action)
        elif self.current_game_idx is not None:
            cloned.reset(str(self.current_game_idx))

        return cloned

    def close(self):
        """关闭环境"""
        if self.task:
            self.task = None
            self.client = None
        self._initialized = False

    def observe(self) -> str:
        """获取当前观察"""
        if not self._initialized:
            raise RuntimeError("Environment not initialized.")
        self.current_obs = self.client.observe()
        return self.current_obs


class AlfWorldDataLoader:
    """AlfWorld数据加载器"""

    def __init__(self, dataset_file: str = None):
        if dataset_file is None:
            dataset_file = get_default_dataset_file()
        self.dataset_file = dataset_file
        self.data = None

    def load(self) -> List[Dict]:
        """加载数据集"""
        if not os.path.exists(self.dataset_file):
            raise FileNotFoundError(f"数据集不存在: {self.dataset_file}")

        with open(self.dataset_file, 'r') as f:
            self.data = json.load(f)

        return self.data

    def get_item(self, idx: int) -> Optional[Dict]:
        """获取单条数据"""
        if self.data is None:
            self.load()
        return self.data[idx] if 0 <= idx < len(self.data) else None

    def parse_trajectory(self, item: Dict) -> List[Tuple[str, str]]:
        """
        解析SFT轨迹为(观察, 动作)序列

        Returns:
            轨迹列表: [(obs1, act1), (obs2, act2), ...]
        """
        conversations = item.get("conversations", [])
        trajectory = []

        # 从第3条开始（跳过system和初始assistant回复）
        current_obs = None
        for conv in conversations[2:]:
            role = conv.get("from")
            value = conv.get("value", "")

            if role == "human":
                current_obs = value
            elif role == "gpt" and current_obs is not None:
                action = value
                # 去除"Action: "前缀
                if action.startswith("Action: "):
                    action = action[8:]
                trajectory.append((current_obs, action))
                current_obs = None

        return trajectory

    def get_task_description(self, item: Dict) -> str:
        """从数据项中提取任务描述"""
        conversations = item.get("conversations", [])
        for conv in conversations:
            if conv.get("from") == "human":
                value = conv.get("value", "")
                # 通常任务描述包含环境描述后的任务目标
                if "Your task is to" in value:
                    # 提取任务描述
                    match = re.search(r"Your task is to (.+?)\.", value)
                    if match:
                        return match.group(1)
                return value
        return ""

    def parse_messages(self, item: Dict) -> List[Dict[str, str]]:
        """
        解析SFT数据为messages格式

        Returns:
            messages列表
        """
        conversations = item.get("conversations", [])
        messages = []

        for conv in conversations:
            role = conv.get("from")
            value = conv.get("value", "")

            if role == "system":
                messages.append({"role": "system", "content": value})
            elif role == "human":
                messages.append({"role": "user", "content": value})
            elif role == "gpt":
                messages.append({"role": "assistant", "content": value})

        return messages
