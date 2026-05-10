====================
Custom Environments
====================

This tutorial shows you how to train RL agents on custom Gymnasium environments.

Registering a Custom Environment
=================================

First, create your environment following the Gymnasium API:

.. code-block:: python

   import gymnasium as gym
   from gymnasium import spaces
   import numpy as np

   class MyCustomEnv(gym.Env):
       """A custom environment example."""

       metadata = {"render_modes": ["human", "rgb_array"]}

       def __init__(self, render_mode=None):
           super().__init__()

           # Define observation space
           self.observation_space = spaces.Box(
               low=-1.0, high=1.0, shape=(4,), dtype=np.float32
           )

           # Define action space (discrete or continuous)
           self.action_space = spaces.Discrete(3)  # or: spaces.Box(-1, 1, (2,))

           self.render_mode = render_mode
           self.state = np.zeros(4)

       def reset(self, seed=None, options=None):
           super().reset(seed=seed)
           self.state = self.np_random.uniform(-1, 1, size=4).astype(np.float32)
           return self.state, {}

       def step(self, action):
           # Simple dynamics
           self.state += 0.1 * action - 0.05 * self.state
           self.state = np.clip(self.state, -1, 1)

           reward = -np.sum(self.state ** 2)
           terminated = np.all(np.abs(self.state) < 0.01)
           truncated = False

           return self.state, reward, terminated, truncated, {}

       def render(self):
           if self.render_mode == "human":
               print(f"State: {self.state}")

   # Register the environment
   gym.register(
       id="MyCustomEnv-v0",
       entry_point="__main__:MyCustomEnv",
   )

Training on the Custom Environment
===================================

Once registered, use it with rl-codes just like any built-in environment:

.. code-block:: python

   from rl_codes import AgentFactory

   factory = AgentFactory()

   # Works with any algorithm that matches the action space type
   agent = factory.create("dqn", "MyCustomEnv-v0")  # Discrete actions
   # agent = factory.create("ppo", "MyCustomEnv-v0")  # Also works!

   # Training loop (same as before)
   env = gym.make("MyCustomEnv-v0")
   # ...

Adding Your Environment to the Registry
==========================================

For full integration, add your environment to the config registry:

.. code-block:: python

   import json

   registry_path = "configs/env_registry.json"
   with open(registry_path, "r") as f:
       registry = json.load(f)

   registry["categories"]["custom"] = {
       "MyCustomEnv-v0": {
           "obs_type": "Box",
           "obs_shape": [4],
           "obs_dtype": "float32",
           "act_type": "Discrete",
           "act_n": 3,
           "reward_range": [-4.0, 0.0],
           "max_steps": 500
       }
   }

   with open(registry_path, "w") as f:
       json.dump(registry, f, indent=2)

Using MuJoCo or Atari Environments
=====================================

.. code-block:: bash

   # Install optional dependencies
   pip install rl-codes[mujoco]
   pip install rl-codes[atari]

   # Train on MuJoCo
   rl-train --algo sac --env HalfCheetah-v4 --episodes 500

   # Train on Atari
   rl-train --algo dqn --env "ALE/Breakout-v5" --episodes 1000

Environment Wrappers
=====================

Use Gymnasium wrappers to modify behavior:

.. code-block:: python

   import gymnasium as gym
   from gymnasium.wrappers import RecordEpisodeStatistics, NormalizeObservation

   # Wrap environment
   env = gym.make("CartPole-v1")
   env = RecordEpisodeStatistics(env)  # Track episode stats
   env = NormalizeObservation(env)     # Normalize observations

   # Train normally
   agent = AgentFactory().create("ppo", "CartPole-v1")
   # The wrapped env works with the same interface

Creating Multi-Environment Setups
==================================

For parallel training, use vectorized environments:

.. code-block:: python

   import gymnasium as gym

   # Vectorized environment (runs multiple envs in parallel)
   envs = gym.make_vec("CartPole-v1", num_envs=4)

   # Training with vectorized envs requires minor adjustments
   states, _ = envs.reset()
   actions = agent.act(states)  # agent should handle batched input

Next Steps
==========

- :doc:`logging_monitoring` — Set up comprehensive logging
- :doc:`/api/factory` — AgentFactory API reference
- :doc:`/algorithms/index` — Choose the right algorithm
