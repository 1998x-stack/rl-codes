"""TD3 — Twin Delayed DDPG (refactored with rl_core)"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import ReplayBuffer
from rl_codes.core.tanh import squash


class TD3Agent(BaseAgent):
    """
    Twin Delayed DDPG (TD3 / DDPG++) with:
    - Dual critics (take min to reduce overestimation)
    - Delayed actor update (every policy_delay=2 steps)
    - Target policy smoothing (clipped Gaussian noise on target actions)
    - Off-policy, ReplayBuffer
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [256, 256])
        self.action_high = config.get("action_high", 1.0)

        # Actor: state -> deterministic action
        self.actor = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.target_actor = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())

        # Dual critics: (state, action) -> Q
        self.critic1 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.critic2 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic1 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic2 = MLP(self.obs_dim + self.act_dim, hidden, 1).to(self.device)
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        self.actor_opt = optim.Adam(
            self.actor.parameters(),
            lr=config.get("learning_rate", 3e-4),
        )
        self.critic_opt = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )

        self.buffer = ReplayBuffer(config.get("buffer_size", 1000000))
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.batch_size = config.get("batch_size", 256)

        # TD3-specific
        self.policy_delay = config.get("policy_delay", 2)
        self.exploration_noise = config.get("exploration_noise", 0.1)
        self.target_noise = config.get("target_noise", 0.2)
        self.target_noise_clip = config.get("target_noise_clip", 0.5)
        self._total_steps = 0

    def reset(self):
        pass

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            action = self.actor(state_t)
            action = squash(action, self.action_high)

            if not deterministic:
                noise = torch.randn_like(action) * self.exploration_noise
                action = action + noise

            action = torch.clamp(action, -self.action_high, self.action_high)
        return action.detach().cpu().numpy()

    def _target_action_with_noise(self, next_states):
        """Compute target actor actions with clipped Gaussian noise."""
        with torch.no_grad():
            next_a = squash(self.target_actor(next_states), self.action_high)
            noise = torch.randn_like(next_a) * self.target_noise
            noise = torch.clamp(noise, -self.target_noise_clip, self.target_noise_clip)
            next_a = next_a + noise
            return torch.clamp(next_a, -self.action_high, self.action_high)

    def update(self, **kwargs):
        if len(self.buffer) < self.batch_size:
            return {"loss_actor": 0, "loss_critic1": 0, "loss_critic2": 0}

        self._total_steps += 1

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.FloatTensor(actions).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device).unsqueeze(1)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device).unsqueeze(1)

        # ---- Critic update ----
        with torch.no_grad():
            next_a = self._target_action_with_noise(ns)
            q1_next = self.target_critic1(torch.cat([ns, next_a], dim=1))
            q2_next = self.target_critic2(torch.cat([ns, next_a], dim=1))
            min_q_next = torch.min(q1_next, q2_next)
            target_q = r + self.gamma * (1 - d) * min_q_next

        q1 = self.critic1(torch.cat([s, a], dim=1))
        q2 = self.critic2(torch.cat([s, a], dim=1))
        critic_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # ---- Delayed actor update ----
        actor_loss = torch.tensor(0.0)
        if self._total_steps % self.policy_delay == 0:
            actor_action = squash(self.actor(s), self.action_high)
            actor_loss = -self.critic1(torch.cat([s, actor_action], dim=1)).mean()

            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            # Soft update targets (both actor and critics)
            for target, source in [
                (self.target_actor, self.actor),
                (self.target_critic1, self.critic1),
                (self.target_critic2, self.critic2),
            ]:
                for tp, sp in zip(target.parameters(), source.parameters()):
                    tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

        return {
            "loss_actor": actor_loss.item(),
            "loss_critic1": critic_loss.item() / 2,
            "loss_critic2": critic_loss.item() / 2,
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
                "actor": self.actor.state_dict(),
                "critic1": self.critic1.state_dict(),
                "critic2": self.critic2.state_dict(),
                "target_actor": self.target_actor.state_dict(),
                "target_critic1": self.target_critic1.state_dict(),
                "target_critic2": self.target_critic2.state_dict(),
                "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic1.load_state_dict(ckpt["critic1"])
        self.critic2.load_state_dict(ckpt["critic2"])
        self.target_actor.load_state_dict(ckpt["target_actor"])
        self.target_critic1.load_state_dict(ckpt["target_critic1"])
        self.target_critic2.load_state_dict(ckpt["target_critic2"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
