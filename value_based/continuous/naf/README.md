# NAF (Normalized Advantage Function)

## Core Idea

NAF extends Q-learning to **continuous action spaces** by parameterizing the advantage function as a quadratic form, ensuring that Q(s, μ(s)) = V(s) (the Q-value is maximized at the policy mean).

**Key equation:**
```
Q(s, a) = V(s) + L(s)·u(s,a) - 0.5 · u(s,a)^T · L(s)^T · L(s) · u(s,a)
```
where:
- u(s, a) = a - μ(s)  (deviation from policy mean)
- L(s) is a lower-triangular matrix (ensures positive-definite curvature)
- Diagonal elements of L are exponentiated to guarantee positive definiteness

The advantage A(s,a) = L·u - 0.5·u^T·L^T·L·u is always ≤ 0 and equals 0 when a = μ(s).

## Recommended Environment

- **Pendulum-v1** — continuous action space, classic benchmark
- Also works well with: MountainCarContinuous-v0, BipedalWalker-v3

## File Structure

```
value_based/continuous/naf/
├── README.md          # This file
├── config.py          # Hyperparameters
└── train.py           # Training script stub
```

## Algorithm Implementation

Main implementation: `rl_algorithms/naf.py`

Class: `NAFAgent` — inherits from `BaseAgent`, uses `NAFNetwork` with V, μ, and L heads. Uses `rl_core.tanh.squash` for action bounding.

## Reference

- Gu, S., Lillicrap, T., Sutskever, I., & Levine, S. (2017). "Continuous Deep Q-Learning with Model-based Acceleration." ICML.
- [arXiv:1603.00748](https://arxiv.org/abs/1603.00748)
