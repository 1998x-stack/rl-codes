"""Agent Factory — 按算法名和环境名创建智能体

Usage:
    factory = AgentFactory("configs/env_registry.json")

    # Simple: let factory auto-config everything
    agent = factory.create("dqn", "CartPole-v1")

    # Advanced: override specific config keys
    agent = factory.create(
        "sac", "HalfCheetah-v4",
        learning_rate=1e-3,
        hidden_sizes=[512, 512],
    )

    # With custom env
    env = gym.make("MyEnv-v0")
    agent = factory.create_from_env("ppo", env)
"""

from typing import Optional
import importlib

import gymnasium as gym

from rl_codes.core.agent import BaseAgent
from rl_codes.core.env_manager import EnvManager


class AgentFactory:
    """
    Factory for creating RL agents.

    Supports:
    - create(algorithm, env_name): auto-config from registry
    - create_from_env(algorithm, env): auto-config from live env
    - register(name, module_path, class_name): add new algorithm at runtime
    """

    # Registry: algorithm name → (module path, class name)
    _registry: dict = {}
    _defaults_registered: bool = False

    def __init__(self, registry_path: Optional[str] = None):
        self.env_mgr = EnvManager(registry_path)
        self._ensure_defaults()

    @classmethod
    def _ensure_defaults(cls) -> None:
        """Register built-in algorithms (idempotent)."""
        if cls._defaults_registered:
            return
        cls._registry["dqn"] = ("rl_codes.algorithms.dqn", "DQNAgent")
        cls._registry["reinforce"] = ("rl_codes.algorithms.reinforce", "ReinforceAgent")
        cls._registry["ppo"] = ("rl_codes.algorithms.ppo", "PPOAgent")
        cls._registry["sac"] = ("rl_codes.algorithms.sac", "SACAgent")
        cls._registry["ddpg"] = ("rl_codes.algorithms.ddpg", "DDPGAgent")
        cls._registry["td3"] = ("rl_codes.algorithms.td3", "TD3Agent")
        cls._registry["tqc"] = ("rl_codes.algorithms.tqc", "TQCAgent")
        cls._registry["gail"] = ("rl_codes.algorithms.gail", "GAILAgent")
        cls._registry["her"] = ("rl_codes.algorithms.her", "HERAgent")
        cls._registry["sac_v1"] = ("rl_codes.algorithms.sac_v1", "SACV1Agent")
        cls._registry["double_dqn"] = ("rl_codes.algorithms.double_dqn", "DoubleDQNAgent")
        cls._registry["dueling_dqn"] = ("rl_codes.algorithms.dueling_dqn", "DuelingDQNAgent")
        cls._registry["c51"] = ("rl_codes.algorithms.c51", "C51Agent")
        cls._registry["rainbow"] = ("rl_codes.algorithms.rainbow", "RainbowAgent")
        cls._registry["naf"] = ("rl_codes.algorithms.naf", "NAFAgent")
        cls._registry["reinforce_baseline"] = (
            "rl_codes.algorithms.reinforce_baseline",
            "ReinforceBaselineAgent",
        )
        cls._registry["reinforce_continuous"] = (
            "rl_codes.algorithms.reinforce_continuous",
            "ReinforceContinuousAgent",
        )
        cls._registry["reparam_pg"] = ("rl_codes.algorithms.reparam_pg", "ReparamPGAgent")
        cls._registry["acktr"] = ("rl_codes.algorithms.acktr", "ACKTRAgent")
        cls._registry["a2c"] = ("rl_codes.algorithms.a2c", "A2CAgent")
        cls._registry["discrete_ppo"] = ("rl_codes.algorithms.discrete_ppo", "DiscretePPOAgent")
        cls._registry["discrete_sac"] = ("rl_codes.algorithms.discrete_sac", "DiscreteSACAgent")
        cls._registry["a3c"] = ("rl_codes.algorithms.a3c", "A3CAgent")
        cls._defaults_registered = True

    @classmethod
    def register(cls, name: str, module_path: str, class_name: str) -> None:
        """Register a new algorithm at runtime."""
        cls._registry[name] = (module_path, class_name)

    @classmethod
    def available(cls) -> list:
        """List all registered algorithm names."""
        cls._ensure_defaults()
        return list(cls._registry.keys())

    def create(self, algorithm: str, env_name: str, **overrides) -> BaseAgent:
        """Create an agent, auto-configured from env registry."""
        config = self.env_mgr.auto_config(env_name, algorithm)
        config.update(overrides)

        agent_cls = self._load_agent_class(algorithm)
        return agent_cls(
            obs_shape=config["obs_shape"],
            act_shape=(config["act_dim"],),
            act_type=config["act_type"],
            config=config,
        )

    def create_from_env(self, algorithm: str, env: gym.Env, **overrides) -> BaseAgent:
        """Create an agent from a live gymnasium environment."""
        obs_shape = env.observation_space.shape
        act_space = env.action_space

        if hasattr(act_space, "n"):
            act_type = "discrete"
            act_shape = (act_space.n,)
        else:
            act_type = "continuous"
            act_shape = act_space.shape

        config = {
            "env_name": env.spec.id if env.spec else "unknown",
            "obs_shape": obs_shape,
            "act_type": act_type,
            "act_dim": act_shape[0],
        }

        if act_type == "continuous":
            config["action_high"] = float(act_space.high[0])

        algo_defaults = self.env_mgr._algo_defaults(algorithm, config)
        config.update(algo_defaults)
        config.update(overrides)

        agent_cls = self._load_agent_class(algorithm)
        return agent_cls(
            obs_shape=obs_shape,
            act_shape=act_shape,
            act_type=act_type,
            config=config,
        )

    def _load_agent_class(self, algorithm: str) -> type:
        """Dynamically import and return the agent class."""
        if algorithm not in self._registry:
            available = ", ".join(self.available())
            raise ValueError(f"Unknown algorithm '{algorithm}'. Available: {available}")

        module_path, class_name = self._registry[algorithm]
        try:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except ImportError as e:
            raise ImportError(f"Cannot load '{algorithm}' from {module_path}: {e}")
