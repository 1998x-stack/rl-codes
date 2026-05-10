# Dueling DQN (Dueling Deep Q-Network)

## Core Idea

Dueling DQN decomposes the Q-function into two separate streams:
- **Value stream** V(s): estimates how good a state is regardless of action
- **Advantage stream** A(s, a): estimates how much better each action is compared to others

**Key equation:**
```
Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
```

The shared backbone learns general state features, while the two heads specialize. This allows the network to learn state values more efficiently, especially in states where the choice of action doesn't matter much.

## Recommended Environment

- **CartPole-v1** — discrete action space, ideal for verification
- Also works well with: MountainCar-v0, Atari games

## File Structure

```
value_based/discrete/dueling_dqn/
├── README.md          # This file
├── config.py          # Hyperparameters
└── train.py           # Training script stub
```

## Algorithm Implementation

Main implementation: `rl_algorithms/dueling_dqn.py`

Class: `DuelingDQNAgent` — inherits from `BaseAgent`, uses custom `DuelingQNetwork` with value and advantage heads.

## Reference

- Wang, Z., Schaul, T., Hessel, M., van Hasselt, H., Leike, J., & Legg, S. (2016). "Dueling Network Architectures for Deep Reinforcement Learning." ICML.
- [arXiv:1511.06581](https://arxiv.org/abs/1511.06581)
