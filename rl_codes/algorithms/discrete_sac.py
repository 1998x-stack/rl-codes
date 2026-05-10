"""Discrete SAC — Soft Actor-Critic for discrete action spaces"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import ReplayBuffer


class DiscreteSACAgent(BaseAgent):
    """
    Soft Actor-Critic for discrete action spaces.

    - Actor outputs categorical distribution over actions
    - Two Q-networks for each action (reduces overestimation)
    - Target Q-networks with soft updates
    - Automatic temperature (entropy coefficient) tuning
    - Off-policy with experience replay
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])

        # Actor network: outputs logits over actions
        self.actor = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)

        # Two Q-networks
        self.qf1 = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.qf2 = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)

        # Target Q-networks
        self.qf1_target = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.qf2_target = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())

        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), lr=config.get("learning_rate", 3e-4)
        )
        self.qf_optimizer = optim.Adam(
            list(self.qf1.parameters()) + list(self.qf2.parameters()),
            lr=config.get("learning_rate", 3e-4),
        )

        # Hyperparams
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)
        self.batch_size = config.get("batch_size", 64)
        self.buffer = ReplayBuffer(config.get("buffer_size", 100000))

        # Entropy / temperature
        self.target_entropy = -np.log(1.0 / self.act_dim) * config.get("entropy_target_scale", 0.98)
        self.log_alpha = torch.tensor(
            np.log(config.get("alpha", 0.2)), requires_grad=True, device=self.device
        )
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=config.get("alpha_lr", 3e-4))

        self.step_counter = 0

    def reset(self):
        pass

    def _get_action_probs(self, state_t):
        """Get action probabilities with numerical stability."""
        logits = self.actor(state_t)
        # Use log-softmax for numerical stability
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        # Clip for stability
        log_probs = torch.clamp(log_probs, min=-20, max=20)
        probs = torch.clamp(probs, min=1e-7, max=1.0)
        return probs, log_probs

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            probs, _ = self._get_action_probs(state_t)

        if deterministic:
            return torch.argmax(probs).item()
        else:
            # Sample from categorical distribution
            dist = torch.distributions.Categorical(probs=probs)
            return dist.sample().item()

    def store(self, state, action, reward, next_state, done):
        """Store a transition in the replay buffer."""
        self.buffer.push(
            np.asarray(state),
            np.asarray([action], dtype=np.int64),
            reward,
            np.asarray(next_state),
            done,
        )

    def update(self, **kwargs):
        """Perform SAC update step."""
        if len(self.buffer) < self.batch_size:
            return {"qf_loss": 0.0, "actor_loss": 0.0, "alpha": self.alpha.item()}

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.LongTensor(actions).squeeze(-1).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device)

        alpha = self.log_alpha.exp()

        # ===== Q-function update =====
        with torch.no_grad():
            next_probs, next_log_probs = self._get_action_probs(ns)
            # Target Q for next states
            next_q1 = self.qf1_target(ns)
            next_q2 = self.qf2_target(ns)
            next_q = torch.min(next_q1, next_q2)
            # Soft value: E[Q(s',a') - α·log π(a'|s')]
            next_v = (next_probs * (next_q - alpha * next_log_probs)).sum(dim=-1)
            q_target = r + self.gamma * next_v * (1 - d)

        # Current Q values for taken actions
        q1 = self.qf1(s).gather(1, a.unsqueeze(1)).squeeze(1)
        q2 = self.qf2(s).gather(1, a.unsqueeze(1)).squeeze(1)

        qf_loss = nn.functional.mse_loss(q1, q_target) + nn.functional.mse_loss(q2, q_target)

        self.qf_optimizer.zero_grad()
        qf_loss.backward()
        self.qf_optimizer.step()

        # ===== Actor update =====
        probs, log_probs = self._get_action_probs(s)
        with torch.no_grad():
            q1_curr = self.qf1(s)
            q2_curr = self.qf2(s)
            q_curr = torch.min(q1_curr, q2_curr)
        actor_loss = (probs * (alpha * log_probs - q_curr)).sum(dim=-1).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ===== Temperature (alpha) update =====
        # We want: E[-log π(a|s)] = target_entropy
        with torch.no_grad():
            entropy = -(probs * log_probs).sum(dim=-1).mean()
        alpha_loss = -(self.log_alpha * (entropy - self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Soft update target networks
        self._soft_update(self.qf1, self.qf1_target, self.tau)
        self._soft_update(self.qf2, self.qf2_target, self.tau)

        self.step_counter += 1

        return {
            "qf_loss": qf_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": alpha.item(),
            "entropy": entropy.item(),
        }

    def _soft_update(self, source, target, tau):
        """Soft update target network parameters."""
        for src_param, tgt_param in zip(source.parameters(), target.parameters()):
            tgt_param.data.copy_(tau * src_param.data + (1.0 - tau) * tgt_param.data)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "qf1": self.qf1.state_dict(),
                "qf2": self.qf2.state_dict(),
                "qf1_target": self.qf1_target.state_dict(),
                "qf2_target": self.qf2_target.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "qf_optimizer": self.qf_optimizer.state_dict(),
                "alpha_optimizer": self.alpha_optimizer.state_dict(),
                "log_alpha": self.log_alpha.item(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.qf1.load_state_dict(ckpt["qf1"])
        self.qf2.load_state_dict(ckpt["qf2"])
        self.qf1_target.load_state_dict(ckpt["qf1_target"])
        self.qf2_target.load_state_dict(ckpt["qf2_target"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        self.qf_optimizer.load_state_dict(ckpt["qf_optimizer"])
        self.alpha_optimizer.load_state_dict(ckpt["alpha_optimizer"])
        self.log_alpha.data = torch.tensor(ckpt.get("log_alpha", np.log(0.2)), device=self.device)
