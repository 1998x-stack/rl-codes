"""NAF — Normalized Advantage Function (refactored with rl_core)

Continuous-action value-based method.
Q(s,a) = V(s) + L(s) · u(s,a) - 0.5 · u(s,a)^T P(s) u(s,a)
where u = a - μ(s), P = L^T L (positive definite)

Uses tanh squashing from rl_codes.core.tanh for continuous actions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List

from rl_codes.core.agent import BaseAgent
from rl_codes.core.buffer import ReplayBuffer
from rl_codes.core.tanh import squash


class NAFNetwork(nn.Module):
    """
    NAF network with three heads:
    - V(s): state value (scalar)
    - μ(s): policy mean (act_dim)
    - L(s): lower-triangular matrix factors (act_dim * (act_dim+1) / 2)

    Q(s,a) = V(s) + L·u - 0.5 * u^T L^T L u
    where u = a - μ(s)
    """

    def __init__(self, input_dim: int, hidden_sizes: List[int], act_dim: int):
        super().__init__()
        self.act_dim = act_dim

        # Shared backbone
        layers = []
        in_size = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        self.shared = nn.Sequential(*layers)

        last_dim = hidden_sizes[-1]

        # Value head: V(s)
        self.value_head = nn.Linear(last_dim, 1)

        # Policy mean head: μ(s)
        self.mu_head = nn.Linear(last_dim, act_dim)

        # L-matrix head: lower-triangular elements
        # Number of lower-triangular entries for act_dim × act_dim matrix
        n_L = act_dim * (act_dim + 1) // 2
        self.L_head = nn.Linear(last_dim, n_L)

    def forward(self, state: torch.Tensor, action: torch.Tensor = None):
        """
        Returns:
            V(s): (batch,) state values
            mu(s): (batch, act_dim) policy means
            Q(s,a): (batch,) Q-values if action provided, else None
        """
        features = self.shared(state)

        # Value
        value = self.value_head(features).squeeze(-1)  # (batch,)

        # Policy mean
        mu = self.mu_head(features)  # (batch, act_dim)

        # L matrix (lower-triangular)
        L_flat = self.L_head(features)  # (batch, n_L)
        L = self._build_L(L_flat)  # (batch, act_dim, act_dim)

        if action is None:
            return value, mu, None

        # Compute Q(s,a)
        u = action - mu  # (batch, act_dim)
        Lu = torch.bmm(L, u.unsqueeze(-1)).squeeze(-1)  # (batch, act_dim)
        quadratic = 0.5 * (Lu**2).sum(dim=1)  # (batch,)
        linear = (Lu * u).sum(dim=1)  # (batch,)

        q_value = value + linear - quadratic  # (batch,)

        return value, mu, q_value

    def _build_L(self, L_flat: torch.Tensor) -> torch.Tensor:
        """
        Build lower-triangular matrix from flat parameters.
        Diagonal elements are exponentiated to ensure positive definiteness.
        """
        batch_size = L_flat.shape[0]
        L = torch.zeros(batch_size, self.act_dim, self.act_dim, device=L_flat.device)

        idx = 0
        for i in range(self.act_dim):
            for j in range(i + 1):
                if i == j:
                    # Diagonal: use exp to ensure positive
                    L[:, i, j] = torch.exp(L_flat[:, idx] + 1e-6)
                else:
                    L[:, i, j] = L_flat[:, idx]
                idx += 1

        return L


class NAFAgent(BaseAgent):
    """
    Normalized Advantage Function for continuous action spaces.

    Learns Q(s,a) = V(s) + advantage, where the advantage is parameterized
    as a quadratic form ensuring Q(s, μ(s)) = V(s) (maximized at the policy mean).
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.action_high = config.get("action_high", 1.0)

        # NAF network and target
        self.naf_net = NAFNetwork(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.target_net = NAFNetwork(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.target_net.load_state_dict(self.naf_net.state_dict())

        self.optimizer = optim.Adam(self.naf_net.parameters(), lr=config.get("learning_rate", 1e-3))
        self.buffer = ReplayBuffer(config.get("buffer_size", 10000))

        # Exploration noise
        self.noise_std = config.get("noise_std", 0.3)
        self.noise_min = config.get("noise_min", 0.05)
        self.noise_decay = config.get("noise_decay", 0.999)
        self.gamma = config.get("gamma", 0.99)
        self.batch_size = config.get("batch_size", 32)
        self.target_update_freq = config.get("target_update_freq", 1000)
        self.step_counter = 0

    def reset(self):
        pass

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # add batch dim
        with torch.no_grad():
            _, mu, _ = self.naf_net(state_t)
        action = mu.cpu().numpy().flatten()

        if not deterministic:
            noise = np.random.normal(0, self.noise_std, size=action.shape)
            action = action + noise

        # Squash with tanh to stay within bounds
        action_t = torch.FloatTensor(action).to(self.device)
        action = squash(action_t, self.action_high).cpu().numpy()

        return action

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss": 0.0}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.FloatTensor(actions).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device)

        # Target Q: use target network's V for next states
        with torch.no_grad():
            target_V, _, _ = self.target_net(ns)
            target = r + self.gamma * target_V * (1 - d)

        # Current Q from NAF network
        _, _, current_q = self.naf_net(s, a)

        loss = nn.functional.mse_loss(current_q, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay noise
        self.noise_std = max(self.noise_min, self.noise_std * self.noise_decay)

        # Update target
        self.step_counter += 1
        if self.step_counter % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.naf_net.state_dict())

        return {"loss": loss.item(), "noise_std": self.noise_std}

    def store(self, state, action, reward, next_state, done):
        self.buffer.push(
            np.asarray(state),
            np.asarray(action),
            reward,
            np.asarray(next_state),
            done,
        )

    def save(self, path):
        torch.save(
            {
                "naf_net": self.naf_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "noise_std": self.noise_std,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.naf_net.load_state_dict(ckpt["naf_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.noise_std = ckpt.get("noise_std", self.noise_min)
