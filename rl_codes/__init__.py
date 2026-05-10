"""RL Codes — 23 Reinforcement Learning Algorithms in PyTorch.

Usage:
    from rl_codes import AgentFactory

    factory = AgentFactory()
    agent = factory.create("ppo", "CartPole-v1")
"""

__version__ = "0.1.0"

from rl_codes.core.factory import AgentFactory
from rl_codes.core.agent import BaseAgent
from rl_codes.core.env_manager import EnvManager
from rl_codes.core.buffer import ReplayBuffer, RolloutBuffer
from rl_codes.core.logger import TrainingLogger

__all__ = [
    "AgentFactory",
    "BaseAgent",
    "EnvManager",
    "ReplayBuffer",
    "RolloutBuffer",
    "TrainingLogger",
]
