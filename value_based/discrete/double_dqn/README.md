# Double DQN (Double Deep Q-Network)

## Core Idea

Double DQN decouples action selection from action evaluation to reduce the overestimation bias inherent in standard DQN. In vanilla DQN, the same network is used for both selecting and evaluating the best next action, leading to systematic overestimation of Q-values.

**Key equation:**
```
y = r + γ * Q_target(s', argmax_a Q_current(s', a))
```

Instead of using max Q_target(s', a), Double DQN uses the current Q-network to select the best action, then evaluates it using the target network.

## Recommended Environment

- **CartPole-v1** — discrete action space, simple to verify correctness
- Also works well with: MountainCar-v0, LunarLander-v2

## File Structure

```
value_based/discrete/double_dqn/
├── README.md          # This file
├── config.py          # Hyperparameters
└── train.py           # Training script stub
```

## Algorithm Implementation

Main implementation: `rl_algorithms/double_dqn.py`

Class: `DoubleDQNAgent` — inherits from `BaseAgent`, follows rl_core patterns.

## Reference

- van Hasselt, H., Guez, A., & Silver, D. (2016). "Deep Reinforcement Learning with Double Q-learning." AAAI.
- [arXiv:1509.06461](https://arxiv.org/abs/1509.06461)
