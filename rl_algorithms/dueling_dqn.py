"""Dueling DQN — Separates value and advantage streams (refactored with rl_core)"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List

from rl_core.agent import BaseAgent
from rl_core.networks import MLP
from rl_core.buffer import ReplayBuffer


class DuelingQNetwork(nn.Module):
    """
    Dueling architecture:
    Q(s, a) = V(s) + A(s, a) - mean(A(s, a'))
    
    Shared backbone → two heads:
    - Value head: 1 output (state value)
    - Advantage head: n_actions outputs (action advantages)
    """

    def __init__(self, input_dim: int, hidden_sizes: List[int], output_dim: int):
        super().__init__()
        # Shared feature extractor
        layers = []
        in_size = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(nn.ReLU())
            in_size = h
        self.shared = nn.Sequential(*layers)

        # Value head → scalar V(s)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_sizes[-1], 1)
        )

        # Advantage head → A(s, a) for each action
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden_sizes[-1], output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared(x)
        value = self.value_head(features)          # (batch, 1)
        advantage = self.advantage_head(features)   # (batch, n_actions)
        # Dueling aggregation: Q = V + A - mean(A)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class DuelingDQNAgent(BaseAgent):
    """
    Dueling Deep Q-Network.
    
    Decomposes Q(s, a) into state value V(s) and advantage A(s, a),
    enabling better learning of state values independently of actions.
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])

        # Dueling Q-network and target network
        self.q_net = DuelingQNetwork(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.target_net = DuelingQNetwork(self.obs_dim, hidden, self.act_dim).to(self.device)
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
        """No internal state to reset."""
        pass

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        if not deterministic and np.random.rand() < self.epsilon:
            return np.random.randint(self.act_dim)
        with torch.no_grad():
            q = self.q_net(state_t)
        return torch.argmax(q).item()

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss": 0.0}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.LongTensor(actions).squeeze(-1).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device)

        # Target Q (standard DQN-style, but uses dueling architecture)
        with torch.no_grad():
            next_q = self.target_net(ns).max(dim=1)[0]
            target = r + self.gamma * next_q * (1 - d)

        # Current Q
        current_q = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        loss = nn.functional.mse_loss(current_q, target)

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
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt.get("epsilon", self.epsilon_min)
