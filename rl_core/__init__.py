"""RL Core — 强化学习基础架构

Provides:
    - AgentFactory: 创建任意算法的智能体
    - EnvManager: 从 registry 加载并配置环境
    - ReplayBuffer, RolloutBuffer: 统一缓冲区
    - MLP, CNN: 共享网络模块
    - TanhSquash: tanh squashing 工具
"""

from rl_core.agent import BaseAgent
from rl_core.factory import AgentFactory
from rl_core.env_manager import EnvManager
from rl_core.buffer import ReplayBuffer, RolloutBuffer
from rl_core.networks import MLP
from rl_core import tanh
from rl_core.logger import TrainingLogger

__version__ = "1.0.0"
