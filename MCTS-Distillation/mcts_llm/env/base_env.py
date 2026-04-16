"""
环境包装器基类
定义统一的环境接口，包含系统提示词和动作解析
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional, List
import copy


@dataclass
class EpisodeResult:
    """回合结果"""
    trajectory: List[Tuple[str, str, float, str]]  # [(obs, action, reward, next_obs), ...]
    total_reward: float
    success: bool
    steps: int
    messages: List[Dict[str, Any]]  # 完整的对话历史


@dataclass
class EnvConfig:
    """环境配置基类"""
    name: str = "base"
    max_steps: int = 50


class BaseEnvWrapper(ABC):
    """
    环境包装器基类

    所有具体环境实现（AlfWorld等）都需要继承此类
    并提供标准化的接口，包括：
    - 系统提示词（conversation_start）
    - 动作解析（parse_action）
    """

    # 环境特定的系统提示词模板，子类应该覆盖
    CONVERSATION_START = []

    def __init__(self, config: EnvConfig = None):
        """
        Args:
            config: 环境配置
        """
        self.config = config or EnvConfig()
        self._initialized = False
        self.current_obs: Optional[str] = None
        self.current_task_id: Optional[str] = None
        self.task_description: str = ""

    @abstractmethod
    def initialize(self) -> bool:
        """
        初始化环境

        Returns:
            是否初始化成功
        """
        pass

    @abstractmethod
    def reset(self, task_id: str) -> str:
        """
        重置环境

        Args:
            task_id: 任务ID

        Returns:
            初始观察
        """
        pass

    @abstractmethod
    def step(self, action: str) -> Tuple[str, float, bool, Dict]:
        """
        执行动作

        Args:
            action: 动作字符串（已由环境解析过）

        Returns:
            (observation, reward, done, info)
        """
        pass

    @abstractmethod
    def parse_action(self, text: str) -> str:
        """
        解析LLM生成的文本为可执行动作

        Args:
            text: LLM生成的原始文本

        Returns:
            解析后的动作字符串

        Raises:
            ValueError: 如果解析失败
        """
        pass

    def get_conversation_start(self, initial_obs: str = "") -> List[Dict[str, str]]:
        """获取初始对话历史

        与 AgentGym 保持一致：
        - user: 系统提示
        - assistant: OK
        - user: initial_obs (包含任务描述和可用动作)
        """
        return copy.deepcopy(self.CONVERSATION_START)

    def build_messages(self, conversation_history: List[Tuple[str, str]], task_description: str = "") -> List[Dict[str, Any]]:
        """
        构建完整的messages对话

        Args:
            conversation_history: [(observation, action), ...] 历史对话
            task_description: 任务描述（用于第一个observation）

        Returns:
            messages格式的对话列表
        """
        messages = self.get_conversation_start()

        # 添加历史对话
        for i, (obs, action) in enumerate(conversation_history):
            # 第一个observation包含任务描述
            if i == 0 and task_description:
                obs = f"Task: {task_description}\n\n{obs}"

            # 添加observation（human）
            messages.append({
                "role": "user",
                "content": obs
            })

            # 添加action（assistant），如果存在
            if action:
                messages.append({
                    "role": "assistant",
                    "content": action
                })

        return messages

    def clone(self) -> 'BaseEnvWrapper':
        """
        克隆环境（用于模拟）

        Returns:
            环境副本
        """
        cloned = copy.deepcopy(self)
        return cloned

    def close(self):
        """关闭环境"""
        self._initialized = False

    def get_task_description(self) -> str:
        """获取当前任务描述"""
        return self.task_description
