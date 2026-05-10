"""SAC v1 — Soft Actor-Critic with separate Value network (refactored with rl_core)

Old-style SAC architecture (Haarnoja et al., 2018) with:
- Actor: state -> (mean, log_std) -> stochastic action
- Q1, Q2: (state, action) -> Q
- V: state -> V(state) — separate value network
- Target V network

This differs from modern SAC (v2) which eliminates the V network
and computes targets directly from Q values.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import ReplayBuffer
from rl_codes.core.tanh import squash, log_prob_correction


class SACV1Agent(BaseAgent):
    """
    Soft Actor-Critic v1 with separate value network:
    - Actor: state -> (mean, log_std) -> stochastic action with tanh
    - Dual critics Q1, Q2: (state, action) -> Q
    - Value network V: state -> V
    - Target value network V_target
    - Entropy regularization with alpha
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [256, 256])
        self.action_high = config.get("action_high", 1.0)

        # Actor: state -> (mean, log_std)
        self.actor_mean = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.actor_log_std = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)

        # Dual critics: (state, action) -> Q
        self.critic1 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.critic2 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)

        # Value network: state -> V
        self.value_net = MLP(self.obs_dim, hidden, 1).to(self.device)
        self.target_value_net = MLP(self.obs_dim, hidden, 1).to(self.device)
        self.target_value_net.load_state_dict(self.value_net.state_dict())

        self.actor_opt = optim.Adam(
            list(self.actor_mean.parameters()) + list(self.actor_log_std.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )
        self.critic_opt = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )
        self.value_opt = optim.Adam(
            self.value_net.parameters(),
            lr=config.get("learning_rate", 3e-4),
        )

        self.buffer = ReplayBuffer(config.get("buffer_size", 1000000))
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.alpha = config.get("alpha", 0.2)
        self.batch_size = config.get("batch_size", 256)

    def reset(self):
        pass

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            mean = self.actor_mean(state_t)
            log_std = torch.clamp(self.actor_log_std(state_t), -20, 2)
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)

            if deterministic:
                z = mean
            else:
                z = dist.rsample()

            action = squash(z, self.action_high)
        return action.detach().cpu().numpy()

    def _sample_action(self, states):
        """Sample actions with log-prob correction for training."""
        mean = self.actor_mean(states)
        log_std = torch.clamp(self.actor_log_std(states), -20, 2)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = squash(z, self.action_high)
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True) - log_prob_correction(z)
        return action, log_prob

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss_actor": 0, "loss_critic": 0, "loss_value": 0}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.FloatTensor(actions).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device).unsqueeze(1)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device).unsqueeze(1)

        # ---- Value network update ----
        # V(s) ≈ E_a[Q(s,a) - alpha * log(pi(a|s))]
        with torch.no_grad():
            q1_s = self.critic1(torch.cat([s, a], dim=1))
            q2_s = self.critic2(torch.cat([s, a], dim=1))
            _ = torch.min(q1_s, q2_s)

        # We need the expected value under the current policy
        with torch.no_grad():
            pi_s, log_pi_s = self._sample_action(s)
            q1_pi = self.critic1(torch.cat([s, pi_s], dim=1))
            q2_pi = self.critic2(torch.cat([s, pi_s], dim=1))
            min_q_pi = torch.min(q1_pi, q2_pi)
            target_v = min_q_pi - self.alpha * log_pi_s

        v = self.value_net(s)
        value_loss = nn.functional.mse_loss(v, target_v)

        self.value_opt.zero_grad()
        value_loss.backward()
        self.value_opt.step()

        # ---- Critic update ----
        # Q(s,a) = r + gamma * (V(s') - alpha * log(pi(a'|s')))
        with torch.no_grad():
            target_v_next = self.target_value_net(ns)
            target_q = r + self.gamma * (1 - d) * target_v_next

        q1 = self.critic1(torch.cat([s, a], dim=1))
        q2 = self.critic2(torch.cat([s, a], dim=1))
        critic_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- Actor update ----
        pi, log_pi = self._sample_action(s)
        q1_pi = self.critic1(torch.cat([s, pi], dim=1))
        q2_pi = self.critic2(torch.cat([s, pi], dim=1))
        min_q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (self.alpha * log_pi - min_q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ---- Soft update target value network ----
        for tp, sp in zip(self.target_value_net.parameters(), self.value_net.parameters()):
            tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

        return {
            "loss_actor": actor_loss.item(),
            "loss_critic": critic_loss.item(),
            "loss_value": value_loss.item(),
        }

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
                "actor_mean": self.actor_mean.state_dict(),
                "actor_log_std": self.actor_log_std.state_dict(),
                "critic1": self.critic1.state_dict(),
                "critic2": self.critic2.state_dict(),
                "value_net": self.value_net.state_dict(),
                "target_value_net": self.target_value_net.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "value_opt": self.value_opt.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor_mean.load_state_dict(ckpt["actor_mean"])
        self.actor_log_std.load_state_dict(ckpt["actor_log_std"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.value_net.load_state_dict(ckpt["value_net"])
        self.target_value_net.load_state_dict(ckpt["target_value_net"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.value_opt.load_state_dict(ckpt["value_opt"])
