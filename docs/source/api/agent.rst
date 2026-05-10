=========
BaseAgent
=========

.. autoclass:: rl_codes.core.agent.BaseAgent
   :members:
   :undoc-members:
   :show-inheritance:

Interface
=========

All algorithms implement:

- ``act(state, deterministic=False)`` → action
- ``store(state, action, reward, next_state, done)`` → store transition
- ``record_reward(state, action, reward, done)`` → record reward
- ``update(**kwargs)`` → gradient update, returns metrics dict
- ``save(path)`` → save model
- ``load(path)`` → load model
- ``reset()`` → reset internal state
- ``update_frequency`` → "per_step" or "per_episode"
