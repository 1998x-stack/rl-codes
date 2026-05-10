"""
Tanh Squashing utilities for continuous action spaces.

Squashes unbounded network outputs to valid action ranges using tanh.
Applies the correct log-probability correction for the transformation.

Usage:
    # In actor forward pass:
    raw_action = self.net(state)  # unbounded
    squashed = torch.tanh(raw_action)  # [-1, 1]
    action = squashed * action_high  # scale to env bounds

    # Log-prob correction (for policy gradient):
    log_prob = dist.log_prob(raw_action)
    log_prob -= tanh_log_prob_correction(raw_action)
"""

import torch


def tanh_log_prob_correction(raw_action: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute the log-probability correction for tanh squashing.

    For y = tanh(x), the Jacobian correction is:
        log|dy/dx| = log(1 - tanh²(x))

    Summed over all action dimensions.

    Args:
        raw_action: Pre-tanh action values, shape (..., action_dim)
        eps: Small constant for numerical stability

    Returns:
        Correction term, shape (..., 1)
    """
    return torch.log(1 - torch.tanh(raw_action).pow(2) + eps).sum(dim=-1, keepdim=True)


def squash_action(raw_action: torch.Tensor, action_high: float = 1.0) -> torch.Tensor:
    """
    Squash raw action to valid action range using tanh.

    Args:
        raw_action: Unbounded network output
        action_high: Environment action bound (assumes symmetric [-high, +high])

    Returns:
        Squashed and scaled action in [-action_high, +action_high]
    """
    return torch.tanh(raw_action) * action_high
