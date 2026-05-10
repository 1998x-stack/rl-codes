"""Tanh Squashing — 连续动作空间的标准 squash 方法

Provides tanh squashing with log-probability Jacobian correction
for all continuous-action algorithms (PPO, SAC, DDPG, TD3).
"""

import torch


def squash(raw: torch.Tensor, high: float = 1.0) -> torch.Tensor:
    """
    Squash unbounded values to [-high, +high] using tanh.

    Args:
        raw: unbounded network output
        high: action bound

    Returns:
        squashed action in [-high, +high]
    """
    return torch.tanh(raw) * high


def log_prob_correction(raw: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute the log-probability correction for tanh squashing.

    For y = tanh(x):
        log|det(dy/dx)| = Σ log(1 - tanh²(x_i))

    This term must be SUBTRACTED from the base distribution log_prob.

    Args:
        raw: pre-tanh values, shape (..., action_dim)
        eps: numerical stability constant

    Returns:
        correction term, shape (..., 1) — sum over action dimensions
    """
    return torch.log(1 - torch.tanh(raw).pow(2) + eps).sum(dim=-1, keepdim=True)


def inverse_squash(action: torch.Tensor, high: float = 1.0, clip: float = 0.999) -> torch.Tensor:
    """
    Recover pre-tanh value from squashed action.

    Used in PPO's get_log_prob to reconstruct z from the stored action.

    Args:
        action: squashed action in [-high, +high]
        high: action bound
        clip: clipping value for numerical stability in atanh

    Returns:
        pre-tanh value z = atanh(action / high)
    """
    clipped = torch.clamp(action / high, -clip, clip)
    return torch.atanh(clipped)


class TanhSquash:
    """Namespace for tanh squashing functions."""

    squash = staticmethod(squash)
    correction = staticmethod(log_prob_correction)
    inverse = staticmethod(inverse_squash)
