"""C51 — Categorical DQN (refactored with rl_core)

Learns a probability distribution over Q-values using N=51 atoms.
Uses KL divergence (cross-entropy) loss instead of MSE.
Requires projection of target distribution onto the current support.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List

from rl_codes.core.agent import BaseAgent
from rl_codes.core.buffer import ReplayBuffer


class C51Network(nn.Module):
    """
    Network that outputs a distribution over Q-values.

    For each action, predicts a probability distribution across N atoms.
    Output shape: (batch, n_actions, n_atoms)
    """

    def __init__(self, input_dim: int, hidden_sizes: List[int], output_dim: int, n_atoms: int = 51):
        super().__init__()
        self.n_atoms = n_atoms
        self.n_actions = output_dim

        layers = []
        in_size = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        layers.append(nn.Linear(in_size, output_dim * n_atoms))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (batch, n_actions, n_atoms)."""
        out = self.net(x)
        return out.view(-1, self.n_actions, self.n_atoms)


class C51Agent(BaseAgent):
    """
    Categorical DQN (C51).

    Instead of learning a single Q-value, learns a distribution Z(s, a)
    over returns. The support is V_min to V_max with N equally-spaced atoms.

    Loss: cross-entropy between predicted distribution and projected target distribution.
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.n_atoms = config.get("n_atoms", 51)
        self.v_min = config.get("v_min", -10.0)
        self.v_max = config.get("v_max", 10.0)
        self.delta_z = (self.v_max - self.v_min) / (self.n_atoms - 1)
        self.z_support = torch.linspace(self.v_min, self.v_max, self.n_atoms).to(self.device)

        # Categorical Q-network and target
        self.q_net = C51Network(self.obs_dim, hidden, self.act_dim, self.n_atoms).to(self.device)
        self.target_net = C51Network(self.obs_dim, hidden, self.act_dim, self.n_atoms).to(
            self.device
        )
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config.get("learning_rate", 1e-3))
        self.buffer = ReplayBuffer(config.get("buffer_size", 10000))

        # Exploration
        self.epsilon = config.get("epsilon_start", 1.0)
        self.epsilon_min = config.get("epsilon_min", 0.1)
        self.epsilon_decay = config.get("epsilon_decay", 0.995)
        self.gamma = config.get("gamma", 0.99)
        self.batch_size = config.get("batch_size", 32)
        self.target_update_freq = config.get("target_update_freq", 1000)
        self.step_counter = 0

    def reset(self):
        pass

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        if not deterministic and np.random.rand() < self.epsilon:
            return np.random.randint(self.act_dim)
        with torch.no_grad():
            # Expected value: E[Z(s,a)] = sum_z z * p(z|s,a)
            logits = self.q_net(state_t)  # (1, n_actions, n_atoms)
            probs = torch.softmax(logits, dim=2)  # (1, n_actions, n_atoms)
            q_values = (probs * self.z_support).sum(dim=2)  # (1, n_actions)
        return torch.argmax(q_values).item()

    def _project_distribution(self, rewards, dones, next_logits):
        """
        Project the target distribution onto the current support.

        For each transition, shift and scale the next-state distribution by
        reward + gamma * z, then project back onto the fixed support.

        Args:
            rewards: (batch,)
            dones: (batch,)
            next_logits: (batch, n_actions, n_atoms)

        Returns:
            projected target distribution: (batch, n_atoms)
        """
        batch_size = rewards.shape[0]
        target_probs = torch.zeros(batch_size, self.n_atoms, device=self.device)

        next_probs = torch.softmax(next_logits, dim=2)  # (batch, n_actions, n_atoms)
        next_actions = (
            (next_probs * self.z_support.unsqueeze(0)).sum(dim=2).argmax(dim=1)
        )  # greedy action by expected value

        # Get the distribution for the selected actions
        tz = rewards + self.gamma * self.z_support * (1 - dones)  # (batch, n_atoms)
        tz = torch.clamp(tz, self.v_min, self.v_max)

        # Compute lower and upper bin indices
        b = (tz - self.v_min) / self.delta_z  # (batch, n_atoms)
        lower = torch.floor(b).long()
        upper = torch.ceil(b).long()

        # Probability mass for selected actions
        probs = next_probs[torch.arange(batch_size), next_actions]  # (batch, n_atoms)

        # Distribute probability mass to lower and upper bins
        for i in range(batch_size):
            target_probs[i].scatter_add_(0, lower[i], probs[i] * (upper[i].float() - b[i]))
            target_probs[i].scatter_add_(0, upper[i], probs[i] * (b[i] - lower[i].float()))

        return target_probs

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss": 0.0}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.LongTensor(actions).squeeze(-1).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device)

        # Get current logits for the actions taken
        current_logits = self.q_net(s)  # (batch, n_actions, n_atoms)
        current_logits = current_logits[torch.arange(self.batch_size), a]  # (batch, n_atoms)

        # Project target distribution
        with torch.no_grad():
            next_logits = self.target_net(ns)  # (batch, n_actions, n_atoms)
            target_probs = self._project_distribution(r, d, next_logits)

        # Cross-entropy loss (KL divergence)
        log_probs = torch.log_softmax(current_logits, dim=1)
        loss = -(target_probs * log_probs).sum(dim=1).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Update target
        self.step_counter += 1
        if self.step_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return {"loss": loss.item(), "epsilon": self.epsilon}

    def store(self, state, action, reward, next_state, done):
        self.buffer.push(
            np.asarray(state),
            np.asarray([action], dtype=np.int64),
            reward,
            np.asarray(next_state),
            done,
        )

    def save(self, path):
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_min)
