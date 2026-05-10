"""Discrete PPO — PPO for discrete action spaces"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import ActorCriticNet
from rl_codes.core.buffer import RolloutBuffer


class DiscretePPOAgent(BaseAgent):
    """
    PPO for discrete action spaces.

    - Shared actor-critic network with Categorical policy
    - GAE advantage estimation
    - Clipped surrogate loss
    - Mini-batch updates over multiple epochs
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

        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.get("learning_rate", 3e-4))

        self.gamma = config.get("gamma", 0.99)
        self.gae_lambda = config.get("gae_lambda", 0.95)
        self.clip_epsilon = config.get("clip_epsilon", 0.2)
        self.epochs = config.get("epochs", 4)
        self.mini_batch_size = config.get("mini_batch_size", 64)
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
            with torch.no_grad():
                features = self.policy.backbone(state_t)
                if log_prob is None:
                    logits = self.policy.actor_head(features)
                    dist = torch.distributions.Categorical(logits=logits)
                    log_prob = dist.log_prob(torch.tensor(action).to(self.device))
                if value is None:
                    value = self.policy.critic(features)
        self.buffer.push(state, action, reward, done, log_prob, value)

    def update(self, **kwargs):
        """Perform PPO update with clipped surrogate loss."""
        if len(self.buffer) < 2:
            return {"loss": 0.0}

        states = np.array(self.buffer.states)
        actions = np.array(self.buffer.actions)

        old_log_probs = torch.stack(
            [
                (
                    lp
                    if isinstance(lp, torch.Tensor)
                    else torch.tensor(float(lp) if lp is not None else 0.0)
                )
                for lp in self.buffer.log_probs
            ]
        ).to(self.device)

        old_values = (
            torch.stack(
                [
                    (
                        v
                        if isinstance(v, torch.Tensor)
                        else torch.tensor(float(v) if v is not None else 0.0)
                    )
                    for v in self.buffer.values
                ]
            )
            .squeeze(-1)
            .to(self.device)
        )

        # Compute GAE
        values_np = old_values.detach().cpu().numpy()
        advantages, returns = self.buffer.compute_gae(values_np, self.gamma, self.gae_lambda)

        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        total_loss = 0
        for _ in range(self.epochs):
            # Generate random indices for mini-batches
            indices = np.random.permutation(len(states_t))
            for start in range(0, len(states_t), self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_idx = indices[start:end]

                mb_states = states_t[mb_idx]
                mb_actions = actions_t[mb_idx]
                mb_old_lp = old_log_probs[mb_idx]
                mb_adv = advantages_t[mb_idx]
                mb_ret = returns_t[mb_idx]

                features = self.policy.backbone(mb_states)
                logits = self.policy.actor_head(features)
                dist = torch.distributions.Categorical(logits=logits)

                # New log probs
                mb_new_lp = dist.log_prob(mb_actions)
                entropy = dist.entropy().mean()

                # Clipped surrogate loss
                ratio = torch.exp(mb_new_lp - mb_old_lp.detach())
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_pred = self.policy.critic(features)
                value_loss = nn.functional.mse_loss(value_pred, mb_ret)

                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                total_loss += loss.item()

        self.buffer.clear()
        return {"total_loss": total_loss}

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
