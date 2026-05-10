"""Unified Buffer Module — 经验回放缓冲区

ReplayBuffer:  off-policy 用 (DQN, SAC, TD3)
RolloutBuffer: on-policy 用 (PPO, REINFORCE, A2C)
"""

import numpy as np
import torch
from typing import Tuple, List, Optional


class ReplayBuffer:
    """
    Off-policy experience replay buffer.

    Stores (state, action, reward, next_state, done) tuples
    and samples mini-batches for training.

    Uses numpy arrays for efficient storage and sampling.

    Args:
        capacity: max number of transitions to store
    """

    def __init__(self, capacity: int = 100000):
        self.capacity = capacity
        self.pos = 0
        self.size = 0

        # Pre-allocate numpy arrays (will resize on first push)
        self.states: Optional[np.ndarray] = None
        self.actions: Optional[np.ndarray] = None
        self.rewards: Optional[np.ndarray] = None
        self.next_states: Optional[np.ndarray] = None
        self.dones: Optional[np.ndarray] = None

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add a transition to the buffer."""
        s = np.asarray(state)
        a = np.asarray(action)
        ns = np.asarray(next_state)

        # Lazy initialization: allocate arrays on first push
        if self.states is None:
            self.states = np.empty((self.capacity, *s.shape), dtype=s.dtype)
            self.actions = np.empty((self.capacity, *a.shape), dtype=a.dtype)
            self.rewards = np.empty(self.capacity, dtype=np.float32)
            self.next_states = np.empty((self.capacity, *ns.shape), dtype=ns.dtype)
            self.dones = np.empty(self.capacity, dtype=bool)

        self.states[self.pos] = s
        self.actions[self.pos] = a
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = ns
        self.dones[self.pos] = done

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a batch of transitions.

        Returns:
            (states, actions, rewards, next_states, dones) as numpy arrays
        """
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def __len__(self) -> int:
        return self.size


class RolloutBuffer:
    """
    On-policy rollout buffer.

    Stores complete episode/trajectory data for PPO, REINFORCE, A2C.
    Supports GAE computation and mini-batch iteration.

    Args:
        capacity: max number of steps to store
    """

    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self.states: List = []
        self.actions: List = []
        self.rewards: List = []
        self.dones: List = []
        self.log_probs: List = []
        self.values: List = []

    def push(
        self,
        state,
        action,
        reward: float,
        done: bool,
        log_prob=None,
        value=None,
    ) -> None:
        """Add a step to the buffer."""
        # Convert action tensor to numpy
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        # Ensure action is a numpy array (not nested)
        action = np.asarray(action).flatten()

        # CRITICAL: log_prob and value must remain as tensors with grad!
        # Do NOT detach them. Only convert if they are not tensors.
        if log_prob is not None and not isinstance(log_prob, torch.Tensor):
            if hasattr(log_prob, "detach"):
                log_prob = log_prob.detach()
            else:
                log_prob = torch.tensor(float(log_prob))

        if value is not None and not isinstance(value, torch.Tensor):
            if hasattr(value, "detach"):
                value = value.detach()
            else:
                value = torch.tensor(float(value))

        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self) -> None:
        """Clear all stored data."""
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()

    def compute_returns(self, gamma: float) -> np.ndarray:
        """
        Compute discounted returns (REINFORCE style).

        G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...

        Returns:
            numpy array of returns, same length as rewards
        """
        returns = []
        G = 0
        for r in reversed(self.rewards):
            G = r + gamma * G
            returns.insert(0, G)
        return np.array(returns, dtype=np.float32)

    def compute_gae(
        self,
        values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).

        Args:
            values: state value estimates V(s_t)
            gamma: discount factor
            gae_lambda: GAE lambda parameter

        Returns:
            (advantages, returns) as numpy arrays
        """
        advantages = []
        gae = 0

        for t in reversed(range(len(self.rewards))):
            if t == len(self.rewards) - 1:
                next_val = 0.0
            else:
                next_val = values[t + 1]

            delta = self.rewards[t] + gamma * next_val * (1 - self.dones[t]) - values[t]
            gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        advantages = np.array(advantages, dtype=np.float32)
        returns = advantages + values
        return advantages, returns

    def __len__(self) -> int:
        return len(self.rewards)
