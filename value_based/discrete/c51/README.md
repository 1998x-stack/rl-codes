# C51 (Categorical DQN)

## Core Idea

C51 learns a **probability distribution** over Q-values instead of a single expected value. It discretizes the return space into N=51 "atoms" and learns the probability mass at each atom.

**Key concepts:**
- **Support**: fixed set of N values from V_min to V_max
- **Distributional Bellman equation**: T_r Z(s,a) = R(s,a) + γ Z(s',a')
- **Projection**: target distribution must be projected back onto the fixed support
- **Loss**: Cross-entropy (KL divergence) between predicted and projected target distributions

The expected Q-value is recovered as: E[Z(s,a)] = Σ z_i * p_i(s,a)

## Recommended Environment

- **CartPole-v1** — discrete action space, simple to verify
- Also effective on: Atari games (where distributional RL shines)

## File Structure

```
value_based/discrete/c51/
├── README.md          # This file
├── config.py          # Hyperparameters
└── train.py           # Training script stub
```

## Algorithm Implementation

Main implementation: `rl_algorithms/c51.py`

Class: `C51Agent` — inherits from `BaseAgent`, uses `C51Network` with (n_actions × n_atoms) output.

## Reference

- Bellemare, M. G., Dabney, W., & Munos, R. (2017). "A Distributional Perspective on Reinforcement Learning." ICML.
- [arXiv:1707.06887](https://arxiv.org/abs/1707.06887)
