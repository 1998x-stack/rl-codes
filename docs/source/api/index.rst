=============
API Reference
=============

.. toctree::
   :maxdepth: 2

   factory
   agent
   buffer
   logger
   networks
   env_manager

Core Classes
============

The rl_codes package exposes these core classes:

- :class:`rl_codes.AgentFactory` — Create agents by name
- :class:`rl_codes.BaseAgent` — Abstract base for all algorithms
- :class:`rl_codes.ReplayBuffer` — Off-policy experience buffer
- :class:`rl_codes.RolloutBuffer` — On-policy experience buffer
- :class:`rl_codes.TrainingLogger` — Unified logging system
- :class:`rl_codes.EnvManager` — Environment registry manager
