"""TQC — Truncated Quantile Critics (SAC++, refactored with rl_core)

Uses multiple critics (N=5), drops top k=2 Q values to reduce overestimation.
Simplified quantile regression approach — each critic produces a single Q estimate,
and we aggregate across critics by truncating the highest values.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import ReplayBuffer
from rl_codes.core.tanh import squash, log_prob_correction


class TQCAgent(BaseAgent):
    """
    Truncated Quantile Critics (TQC) with:
    - N critics (default N=5), each produces Q(s,a)
    - Truncate highest k Q values (default k=2) before computing target
    - Stochastic actor with entropy regularization (SAC-style)
    - Off-policy, ReplayBuffer
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [256, 256])
        self.action_high = config.get("action_high", 1.0)

        # Number of critics and how many top values to truncate
        self.n_critics = config.get("n_critics", 5)
        self.n_drop = config.get("n_drop", 2)

        # Actor: state -> (mean, log_std)
        self.actor_mean = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.actor_log_std = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)

        # Multiple critics
        self.critics = nn.ModuleList(
            [
                MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
                for _ in range(self.n_critics)
            ]
        )
        self.target_critics = nn.ModuleList(
            [
                MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
                for _ in range(self.n_critics)
            ]
        )
        for i in range(self.n_critics):
            self.target_critics[i].load_state_dict(self.critics[i].state_dict())

        self.actor_opt = optim.Adam(
            list(self.actor_mean.parameters()) + list(self.actor_log_std.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )
        self.critic_opt = optim.Adam(
            list(self.critics.parameters()),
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
            return {"loss_actor": 0, "loss_critic": 0}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.FloatTensor(actions).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device).unsqueeze(1)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device).unsqueeze(1)

        # ---- Critic update ----
        with torch.no_grad():
            next_a, next_lp = self._sample_action(ns)

            # Get all target Q values from all critics
            target_qs = []
            for i in range(self.n_critics):
                q_next = self.target_critics[i](torch.cat([ns, next_a], dim=1))
                target_qs.append(q_next)

            # Stack: shape (batch, n_critics, 1)
            all_q_next = torch.stack(target_qs, dim=1).squeeze(-1)  # (batch, n_critics)

            # Truncate highest k values
            n_keep = self.n_critics - self.n_drop
            sorted_q = torch.sort(all_q_next, dim=1, descending=True).values
            kept_q = sorted_q[:, n_keep:]  # keep lowest n_keep values
            min_q_next = kept_q.mean(dim=1, keepdim=True)  # average of kept values

            target_q = r + self.gamma * (1 - d) * (min_q_next - self.alpha * next_lp)

        # Update all critics
        critic_loss = 0
        for i in range(self.n_critics):
            q_i = self.critics[i](torch.cat([s, a], dim=1))
            critic_loss += nn.functional.mse_loss(q_i, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- Actor update ----
        pi, log_pi = self._sample_action(s)
        q_pi_all = []
        for i in range(self.n_critics):
            q_pi_all.append(self.critics[i](torch.cat([s, pi], dim=1)))

        # Use minimum Q across critics for actor loss
        min_q_pi = torch.min(torch.cat(q_pi_all, dim=1), dim=1, keepdim=True).values
        actor_loss = (self.alpha * log_pi - min_q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # ---- Soft update targets ----
        for i in range(self.n_critics):
            for tp, sp in zip(self.target_critics[i].parameters(), self.critics[i].parameters()):
                tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

        return {"loss_actor": actor_loss.item(), "loss_critic": critic_loss.item()}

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
                "critics": self.critics.state_dict(),
                "target_critics": self.target_critics.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor_mean.load_state_dict(ckpt["actor_mean"])
        self.actor_log_std.load_state_dict(ckpt["actor_log_std"])
        self.critics.load_state_dict(ckpt["critics"])
        self.target_critics.load_state_dict(ckpt["target_critics"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
