"""Environment Manager — 从 registry 加载并配置环境

Usage:
    mgr = EnvManager("configs/env_registry.json")
    env = mgr.make("CartPole-v1")
    info = mgr.info("CartPole-v1")
    all_envs = mgr.list("classic_control")
"""

import json
import os
from pathlib import Path
from typing import Optional

import gymnasium as gym
from gymnasium import Env


# Atari requires explicit registration
try:
    import ale_py
    gym.register_envs(ale_py)
except ImportError:
    pass


class EnvManager:
    """
    Environment registry and factory.

    Loads env_registry.json and provides:
    - make(env_name): create a configured gymnasium Env
    - info(env_name): get state/action/reward info dict
    - list(category): list env names in a category
    - auto_config(env_name): build agent config from env properties
    """

    def __init__(self, registry_path: Optional[str] = None):
        """
        Args:
            registry_path: path to env_registry.json. If None, searches
                configs/env_registry.json relative to this file.
        """
        if registry_path is None:
            registry_path = str(Path(__file__).parent.parent / "configs" / "env_registry.json")

        self.registry_path = registry_path
        self._data = self._load_registry()

    def _load_registry(self) -> dict:
        """Load and validate the registry JSON."""
        with open(self.registry_path, "r") as f:
            data = json.load(f)

        if "categories" not in data:
            raise ValueError(f"Invalid registry: missing 'categories' key in {self.registry_path}")

        return data

    def info(self, env_name: str) -> Optional[dict]:
        """
        Get environment info dict (state/action/reward details).

        Returns None if env not found in registry.
        """
        for category, envs in self._data.get("categories", {}).items():
            if env_name in envs:
                return envs[env_name]
        return None

    def list(self, category: Optional[str] = None) -> list:
        """
        List environment names.

        Args:
            category: specific category name, or None for all envs
        """
        if category:
            return list(self._data.get("categories", {}).get(category, {}).keys())
        result = []
        for cat_envs in self._data.get("categories", {}).values():
            result.extend(cat_envs.keys())
        return result

    def category_of(self, env_name: str) -> Optional[str]:
        """Get the category name for an environment."""
        for category, envs in self._data.get("categories", {}).items():
            if env_name in envs:
                return category
        return None

    def make(
        self,
        env_name: str,
        render_mode: Optional[str] = None,
        wrappers: Optional[list] = None,
    ) -> Env:
        """
        Create a gymnasium environment with optional wrappers.

        Args:
            env_name: registered env name, e.g. "CartPole-v1"
            render_mode: render mode string, e.g. "rgb_array"
            wrappers: list of wrapper classes to apply (in order)

        Returns:
            configured gymnasium Env
        """
        kwargs = {}
        if render_mode:
            kwargs["render_mode"] = render_mode

        env = gym.make(env_name, **kwargs)

        if wrappers:
            for wrapper_cls in wrappers:
                env = wrapper_cls(env)

        return env

    def auto_config(self, env_name: str, algorithm: str) -> dict:
        """
        Build algorithm config from env properties.

        Automatically determines:
        - action_high for continuous envs
        - network input sizes
        - appropriate default hyperparameters

        Args:
            env_name: registered env name
            algorithm: algorithm name ("dqn", "ppo", "sac", etc.)

        Returns:
            dict: merged config for the algorithm
        """
        info = self.info(env_name)
        if info is None:
            raise ValueError(f"Environment '{env_name}' not found in registry")

        config = {
            "env_name": env_name,
            "obs_shape": tuple(info.get("obs_shape", [])),
            "act_type": info.get("act_type", "").lower(),
            "act_dim": info.get("act_n") or (info.get("act_dim", [None])[0] or 1),
        }

        # Continuous envs: extract action_high
        if info.get("act_type") == "Box" and info.get("act_high"):
            act_high = info["act_high"]
            if isinstance(act_high, list):
                config["action_high"] = float(act_high[0])
            else:
                config["action_high"] = float(act_high)

        # Algorithm-specific defaults
        algo_defaults = self._algo_defaults(algorithm, config)
        config.update(algo_defaults)

        # Prefer latest env versions
        env_name = config.get("env_name", "")
        if env_name.endswith("-v4") and not env_name.startswith("ALE/"):
            v5_name = env_name[:-3] + "-v5"
            try:
                import gymnasium as gym
                gym.make(v5_name)
                config["env_name"] = v5_name
            except Exception:
                pass  # v5 not available, keep v4

        return config

    def _algo_defaults(self, algorithm: str, env_config: dict) -> dict:
        """Return algorithm-specific default hyperparameters."""
        defaults = {
            "dqn": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-3,
                "gamma": 0.99,
                "batch_size": 32,
                "buffer_size": 10000,
                "target_update_freq": 1000,
                "epsilon_start": 1.0,
                "epsilon_min": 0.1,
                "epsilon_decay": 0.995,
            },
            "reinforce": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-2,
                "gamma": 0.99,
            },
            "ppo": {
                "hidden_sizes": [64, 64],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_epsilon": 0.2,
                "epochs": 10,
                "mini_batch_size": 64,
            },
            "sac": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "alpha": 0.2,
                "batch_size": 256,
                "buffer_size": 1000000,
            },
            "double_dqn": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-3,
                "gamma": 0.99,
                "batch_size": 32,
                "buffer_size": 10000,
                "target_update_freq": 1000,
                "epsilon_start": 1.0,
                "epsilon_min": 0.1,
                "epsilon_decay": 0.995,
            },
            "dueling_dqn": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-3,
                "gamma": 0.99,
                "batch_size": 32,
                "buffer_size": 10000,
                "target_update_freq": 1000,
                "epsilon_start": 1.0,
                "epsilon_min": 0.1,
                "epsilon_decay": 0.995,
            },
            "c51": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-3,
                "gamma": 0.99,
                "batch_size": 32,
                "buffer_size": 10000,
                "target_update_freq": 1000,
                "epsilon_start": 1.0,
                "epsilon_min": 0.1,
                "epsilon_decay": 0.995,
                "n_atoms": 51,
                "v_min": -10.0,
                "v_max": 10.0,
            },
            "naf": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-3,
                "gamma": 0.99,
                "batch_size": 64,
                "buffer_size": 10000,
                "target_update_freq": 1000,
                "noise_std": 0.3,
                "noise_min": 0.05,
                "noise_decay": 0.999,
            },
            "reinforce_baseline": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-2,
                "gamma": 0.99,
                "vf_coef": 0.5,
            },
            "reinforce_continuous": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-2,
                "gamma": 0.99,
            },
            "reparam_pg": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-2,
                "gamma": 0.99,
            },
            "acktr": {
                "hidden_sizes": [64, 64],
                "learning_rate": 1e-2,
                "gamma": 0.99,
                "vf_coef": 0.5,
                "kl_threshold": 0.01,
            },
            "a2c": {
                "hidden_sizes": [64, 64],
                "learning_rate": 7e-4,
                "gamma": 0.99,
                "gae_lambda": 1.0,
                "entropy_coef": 0.01,
                "value_coef": 0.5,
                "max_grad_norm": 0.5,
                "buffer_size": 2048,
            },
            "discrete_ppo": {
                "hidden_sizes": [64, 64],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "gae_lambda": 0.95,
                "clip_epsilon": 0.2,
                "epochs": 4,
                "mini_batch_size": 64,
                "entropy_coef": 0.01,
                "value_coef": 0.5,
                "max_grad_norm": 0.5,
                "buffer_size": 2048,
            },
            "discrete_sac": {
                "hidden_sizes": [64, 64],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "alpha": 0.2,
                "batch_size": 64,
                "buffer_size": 100000,
            },
            "a3c": {
                "hidden_sizes": [64, 64],
                "learning_rate": 7e-4,
                "gamma": 0.99,
                "n_step": 5,
                "entropy_coef": 0.01,
                "value_coef": 0.5,
                "max_grad_norm": 0.5,
                "buffer_size": 2048,
            },
            # Continuous actor-critic algorithms
            "ddpg": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "batch_size": 256,
                "buffer_size": 1000000,
                "ou_theta": 0.15,
                "ou_sigma": 0.2,
            },
            "td3": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "batch_size": 256,
                "buffer_size": 1000000,
                "policy_delay": 2,
                "exploration_noise": 0.1,
                "target_noise": 0.2,
                "target_noise_clip": 0.5,
            },
            "tqc": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "alpha": 0.2,
                "batch_size": 256,
                "buffer_size": 1000000,
                "n_critics": 5,
                "n_drop": 2,
            },
            "gail": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "discriminator_lr": 1e-3,
                "gamma": 0.99,
                "tau": 0.005,
                "alpha": 0.2,
                "batch_size": 256,
                "buffer_size": 1000000,
                "expert_buffer_size": 100000,
                "gail_coeff": 1.0,
                "disc_update_freq": 1,
            },
            "her": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "alpha": 0.2,
                "batch_size": 256,
                "buffer_size": 1000000,
                "future_k": 4,
                "her_ratio": 0.5,
                "goal_dim": None,
            },
            "sac_v1": {
                "hidden_sizes": [256, 256],
                "learning_rate": 3e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "alpha": 0.2,
                "batch_size": 256,
                "buffer_size": 1000000,
            },
        }
        return defaults.get(algorithm, {})

    @property
    def categories(self) -> list:
        """List all category names."""
        return list(self._data.get("categories", {}).keys())

    @property
    def version(self) -> str:
        return self._data.get("version", "unknown")
