"""Base Agent Interface — 所有算法必须实现的抽象基类"""

from abc import ABC, abstractmethod
from typing import Any, Optional
import numpy as np
import torch


class BaseAgent(ABC):
    """
    所有 RL 算法的抽象基类。

    统一接口：
    - reset()          → 重置 agent 内部状态
    - act(state)       → 返回 action (numpy array 或 int)
    - update()         → 从缓存的经验中学习
    - save(path)       → 保存模型
    - load(path)       → 加载模型

    子类需要实现的核心方法：
    - _build_networks()  → 构建网络结构
    - _select_action()   → 根据策略选择动作
    - _update()          → 执行梯度更新
    """

    def __init__(
        self,
        obs_shape: tuple,
        act_shape: tuple,
        act_type: str,       # "discrete" | "continuous"
        config: dict,
    ):
        """
        Args:
            obs_shape: 状态空间 shape，如 (4,) 或 (376,) 或 (210,160,3)
            act_shape: 动作空间 shape，离散为 (n,) 连续为 (dim,)
            act_type: "discrete" 或 "continuous"
            config: 算法超参数字典
        """
        self.obs_shape = obs_shape
        self.act_shape = act_shape
        self.act_type = act_type
        self.config = config

        self.device = torch.device(
            config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        self.obs_dim = int(np.prod(obs_shape))

        # Action info
        if act_type == "discrete":
            self.act_dim = int(act_shape[0])
        else:
            self.act_dim = int(act_shape[0])
            self.action_high = config.get("action_high", 1.0)

    @abstractmethod
    def reset(self) -> None:
        """Reset agent's internal state (e.g., episode buffer)."""
        ...

    @abstractmethod
    def act(self, state: np.ndarray, deterministic: bool = False) -> Any:
        """
        Select an action.

        Args:
            state: current observation (numpy array)
            deterministic: if True, use deterministic action (no exploration)

        Returns:
            action: numpy array (continuous) or int (discrete)
        """
        ...

    @abstractmethod
    def update(self, *args, **kwargs) -> dict:
        """
        Perform a learning step.

        Returns:
            dict: loss metrics for logging
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Save model weights to file."""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Load model weights from file."""
        ...

    def to(self, device: torch.device) -> "BaseAgent":
        """Move all networks to device."""
        self.device = device
        return self

    @property
    def name(self) -> str:
        """Algorithm name, e.g. 'dqn', 'ppo', 'sac'."""
        return self.__class__.__name__.lower().replace("agent", "")

    @property
    def update_frequency(self) -> str:
        """How often to call update(): 'per_step' or 'per_episode'."""
        return "per_step"
