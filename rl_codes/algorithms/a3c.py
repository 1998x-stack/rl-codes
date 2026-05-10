"""A3C — Asynchronous Advantage Actor-Critic (simplified single-process)

Simplified single-process version that uses n-step returns instead of GAE.
No actual async workers — behaves like a single-threaded A3C worker.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import ActorCriticNet
from rl_codes.core.buffer import RolloutBuffer


class A3CAgent(BaseAgent):
    """
    Asynchronous Advantage Actor-Critic (simplified single-process).

    - Shared actor-critic network
    - N-step returns instead of GAE
    - Actor loss: -log π(a|s) * A(s,a)
    - Critic loss: MSE(V(s), n-step returns)
    - Entropy bonus for exploration
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.policy = ActorCriticNet(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            act_type=act_type,
            hidden_sizes=hidden,
        ).to(self.device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.get("learning_rate", 7e-4))

        self.gamma = config.get("gamma", 0.99)
        self.n_step = config.get("n_step", 5)  # n-step return horizon
        self.entropy_coef = config.get("entropy_coef", 0.01)
        self.value_coef = config.get("value_coef", 0.5)
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        self.buffer = RolloutBuffer(config.get("buffer_size", 2048))

    @property
    def update_frequency(self) -> str:
        return "per_episode"

    def reset(self):
        self.buffer.clear()

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            features = self.policy.backbone(state_t)
            logits = self.policy.actor_head(features)
            dist = torch.distributions.Categorical(logits=logits)
            value = self.policy.critic(features)

            if deterministic:
                action = torch.argmax(logits).item()
            else:
                action = dist.sample().item()

            log_prob = dist.log_prob(torch.tensor(action).to(self.device))

        self.buffer.push(state, action, 0.0, False, log_prob, value)
        return action

    def record_reward(self, state, action, reward, done, log_prob=None, value=None):
        """Record a step for on-policy training."""
        if log_prob is None or value is None:
            state_t = torch.FloatTensor(state).to(self.device)
            features = self.policy.backbone(state_t)
            if log_prob is None:
                logits = self.policy.actor_head(features)
                dist = torch.distributions.Categorical(logits=logits)
                log_prob = dist.log_prob(torch.tensor(action).to(self.device))
            if value is None:
                value = self.policy.critic(features)
        self.buffer.push(state, action, reward, done, log_prob, value)

    def _compute_nstep_returns(self):
        """Compute n-step returns for the buffer."""
        rewards = self.buffer.rewards
        dones = self.buffer.dones
        values = []
        for v in self.buffer.values:
            if isinstance(v, torch.Tensor):
                values.append(v.detach().cpu().item())
            else:
                values.append(float(v))

        returns = []
        n = self.n_step
        for t in range(len(rewards)):
            R = 0.0
            for i in range(n):
                if t + i >= len(rewards):
                    break
                R = rewards[t + i] + self.gamma * R * (1 - dones[t + i])
                if dones[t + i]:
                    break
            else:
                # Add bootstrap value if we didn't terminate
                if t + n < len(values):
                    R += (self.gamma**n) * values[t + n]

            returns.append(R)

        return np.array(returns, dtype=np.float32)

    def update(self, **kwargs):
        """Perform A3C update using n-step returns."""
        if len(self.buffer) < 2:
            return {"loss": 0.0}

        states = np.array(self.buffer.states)
        actions = np.array(self.buffer.actions)

        # Compute n-step returns
        returns = self._compute_nstep_returns()

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # Compute advantages
        old_values = []
        for v in self.buffer.values:
            if isinstance(v, torch.Tensor):
                old_values.append(v.detach().cpu().item())
            else:
                old_values.append(float(v))
        old_values = np.array(old_values, dtype=np.float32)
        advantages = returns - old_values

        advantages_t = torch.FloatTensor(advantages).to(self.device)

        # Forward pass
        features = self.policy.backbone(states_t)
        logits = self.policy.actor_head(features)
        dist = torch.distributions.Categorical(logits=logits)

        # Actor loss
        log_probs = dist.log_prob(actions_t)
        actor_loss = -(log_probs * advantages_t.detach()).mean()

        # Entropy bonus
        entropy = dist.entropy().mean()

        # Critic loss
        values = self.policy.critic(features)
        critic_loss = nn.functional.mse_loss(values, returns_t)

        # Combined loss
        loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.buffer.clear()
        return {
            "loss": loss.item(),
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item(),
        }

    def save(self, path):
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
