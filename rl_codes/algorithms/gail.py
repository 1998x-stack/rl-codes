"""GAIL — Generative Adversarial Imitation Learning (refactored with rl_core)

Generator (actor) tries to fool discriminator.
Discriminator tries to distinguish expert from agent trajectories.
Uses a simple expert baseline (pre-trained or hardcoded policy).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import ReplayBuffer
from rl_codes.core.tanh import squash


class GAILAgent(BaseAgent):
    """
    Generative Adversarial Imitation Learning with:
    - Generator (actor): policy that generates trajectories
    - Discriminator: binary classifier distinguishing expert vs agent
    - Reward from discriminator: -log(1 - D(s, a))
    - Expert data stored separately
    - Off-policy, ReplayBuffer for agent; fixed expert buffer
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [256, 256])
        self.action_high = config.get("action_high", 1.0)

        # Actor (generator): state -> action distribution
        self.actor_mean = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.actor_log_std = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)

        # Dual critics for actor training (SAC-style)
        self.critic1 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.critic2 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic1 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic2 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        # Discriminator: (state, action) -> probability of being expert
        self.discriminator = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)

        # Optimizers
        self.actor_opt = optim.Adam(
            list(self.actor_mean.parameters()) + list(self.actor_log_std.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )
        self.critic_opt = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )
        self.disc_opt = optim.Adam(
            self.discriminator.parameters(),
            lr=config.get("discriminator_lr", 1e-3),
        )

        self.buffer = ReplayBuffer(config.get("buffer_size", 1000000))
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.alpha = config.get("alpha", 0.2)
        self.batch_size = config.get("batch_size", 256)

        # Expert buffer (stores expert transitions)
        self.expert_buffer = ReplayBuffer(config.get("expert_buffer_size", 100000))
        self._expert_ready = False

        # GAIL hyperparams
        self.gail_coeff = config.get("gail_coeff", 1.0)
        self.disc_grad_pen = config.get("disc_grad_pen", 10.0)
        self.disc_update_freq = config.get("disc_update_freq", 1)
        self._update_count = 0

    def reset(self):
        pass

    def set_expert_data(self, states, actions, rewards, next_states, dones):
        """Load expert demonstration data."""
        for i in range(len(states)):
            self.expert_buffer.push(
                np.asarray(states[i]),
                np.asarray(actions[i]),
                rewards[i],
                np.asarray(next_states[i]),
                dones[i],
            )
        self._expert_ready = True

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
        log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True) - torch.log(
            1 - torch.tanh(z).pow(2) + 1e-6
        ).sum(dim=-1, keepdim=True)
        return action, log_prob

    def _discriminator_reward(self, states, actions):
        """Compute GAIL reward: -log(1 - D(s, a))."""
        sa = torch.cat([states, actions], dim=1)
        d_prob = torch.sigmoid(self.discriminator(sa))
        # Reward: higher when discriminator thinks it's expert
        return -torch.log(1 - d_prob + 1e-8)

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size or not self._expert_ready:
            return {"loss_actor": 0, "loss_critic": 0, "loss_disc": 0}

        self._update_count += 1

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        exp_states, exp_actions, _, _, _ = self.expert_buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.FloatTensor(actions).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device).unsqueeze(1)

        es = torch.FloatTensor(exp_states).to(self.device)
        ea = torch.FloatTensor(exp_actions).to(self.device)

        # ---- Discriminator update ----
        disc_loss = torch.tensor(0.0)
        if self._update_count % self.disc_update_freq == 0:
            # Agent samples: should be classified as 0 (not expert)
            agent_sa = torch.cat([s, a], dim=1)
            agent_logits = self.discriminator(agent_sa)
            agent_loss = nn.functional.binary_cross_entropy_with_logits(
                agent_logits, torch.zeros_like(agent_logits)
            )

            # Expert samples: should be classified as 1 (expert)
            expert_sa = torch.cat([es, ea], dim=1)
            expert_logits = self.discriminator(expert_sa)
            expert_loss = nn.functional.binary_cross_entropy_with_logits(
                expert_logits, torch.ones_like(expert_logits)
            )

            disc_loss = agent_loss + expert_loss

            self.disc_opt.zero_grad()
            disc_loss.backward()
            self.disc_opt.step()

        # ---- Compute GAIL rewards ----
        with torch.no_grad():
            gail_r = self._discriminator_reward(s, a)

        # ---- Critic update ----
        with torch.no_grad():
            next_a, next_lp = self._sample_action(ns)
            q1_next = self.target_critic1(torch.cat([ns, next_a], dim=1))
            q2_next = self.target_critic2(torch.cat([ns, next_a], dim=1))
            min_q_next = torch.min(q1_next, q2_next)
            target_q = gail_r + self.gamma * (1 - d) * (min_q_next - self.alpha * next_lp)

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

        # ---- Soft update targets ----
        for target, source in [
            (self.target_critic1, self.critic1),
            (self.target_critic2, self.critic2),
        ]:
            for tp, sp in zip(target.parameters(), source.parameters()):
                tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

        return {
            "loss_actor": actor_loss.item(),
            "loss_critic": critic_loss.item(),
            "loss_disc": disc_loss.item(),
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
                "target_critic1": self.target_critic1.state_dict(),
                "target_critic2": self.target_critic2.state_dict(),
                "discriminator": self.discriminator.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
                "disc_opt": self.disc_opt.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor_mean.load_state_dict(ckpt["actor_mean"])
        self.actor_log_std.load_state_dict(ckpt["actor_log_std"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.target_critic2.load_state_dict(ckpt["target_critic2"])
        self.discriminator.load_state_dict(ckpt["discriminator"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.disc_opt.load_state_dict(ckpt["disc_opt"])
