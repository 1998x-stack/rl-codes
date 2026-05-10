=========
Changelog
=========

v0.1.0 (2026-05-10)
====================

First release!

**Algorithms (23):**

- Value-Based: DQN, Double DQN, Dueling DQN, C51, Rainbow, NAF
- Policy Gradient: REINFORCE, REINFORCE+Baseline, REINFORCE-C, Reparam PG, ACKTR
- Actor-Critic: A2C, A3C, Discrete PPO, Discrete SAC, SAC, SAC-v1, PPO, DDPG, TD3, TQC, GAIL, HER

**Features:**

- Factory pattern for algorithm creation
- Unified training CLI (``rl-train``)
- Comprehensive logging (console, CSV, TensorBoard)
- Tanh squashing for continuous actions
- Environment registry (126 environments)
- Experiment runner framework
