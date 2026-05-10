==========
Algorithms
==========

RL Codes implements **23 algorithms** across 3 categories.

.. toctree::
   :maxdepth: 2

   value_based
   policy_gradient
   actor_critic

Algorithm Comparison
====================

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 20 20

   * - Algorithm
     - Type
     - On/Off Policy
     - Best For
     - Complexity
   * - DQN
     - Value-Based
     - Off
     - Discrete envs
     - Low
   * - Rainbow
     - Value-Based
     - Off
     - Atari games
     - High
   * - PPO
     - Actor-Critic
     - On
     - General purpose
     - Medium
   * - SAC
     - Actor-Critic
     - Off
     - Continuous control
     - Medium
   * - TD3
     - Actor-Critic
     - Off
     - Deterministic control
     - Medium
