"""PPO — Proximal Policy Optimization (refactored with rl_core)"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import ActorCriticNet
from rl_codes.core.buffer import RolloutBuffer
from rl_codes.core.tanh import squash, log_prob_correction, inverse_squash


class PPOAgent(BaseAgent):
    """
    PPO with:
    - Shared actor-critic network
    - GAE advantage estimation
    - Clipped surrogate loss
    - Tanh squashing for continuous actions
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.action_high = config.get("action_high", 1.0)

        self.policy = ActorCriticNet(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            act_type=act_type,
            hidden_sizes=hidden,
            action_high=self.action_high,
        ).to(self.device)

        self.optimizer = optim.Adam(self.policy.parameters(), lr=config.get("learning_rate", 3e-4))

        # PPO hyperparams
        self.gamma = config.get("gamma", 0.99)
        self.gae_lambda = config.get("gae_lambda", 0.95)
        self.clip_epsilon = config.get("clip_epsilon", 0.2)
        self.epochs = config.get("epochs", 10)
        self.mini_batch_size = config.get("mini_batch_size", 64)
        self.buffer = RolloutBuffer(config.get("buffer_size", 2048))

    @property
    def update_frequency(self) -> str:
        return "per_episode"

    def reset(self):
        self.buffer.clear()

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        action, log_prob, value = self._policy_step(state_t)
        self.buffer.push(state, action, 0, False, log_prob, value)
        if isinstance(action, torch.Tensor):
            return action.detach().cpu().numpy().flatten()
        return action

    def _policy_step(self, state_t):
        features = self.policy.backbone(state_t)
        critic_val = self.policy.critic(features)

        if self.act_type == "discrete":
            logits = self.policy.actor_head(features)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            return action.item(), log_prob, critic_val
        else:
            mean = self.policy.actor_mean(features)
            log_std = torch.clamp(self.policy.actor_log_std(features), -20, 2)
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)
            z = dist.rsample()
            action = squash(z, self.action_high)
            correction = log_prob_correction(z)
            log_prob = dist.log_prob(z).sum(dim=-1, keepdim=True) - correction
            return action.squeeze(0), log_prob.squeeze(0), critic_val

    def record_reward(self, state, action, reward, done, log_prob=None, value=None):
        """Record a step (for external training loop)."""
        self.buffer.push(state, action, reward, done, log_prob, value)

    def update(self, **kwargs):
        """Perform PPO update on collected rollout."""
        states = np.array(self.buffer.states)
        actions = np.array(self.buffer.actions)
        # Handle log_probs and values that may be scalars or tensors
        old_log_probs = torch.stack(
            [
                (
                    lp
                    if isinstance(lp, torch.Tensor)
                    else torch.tensor(float(lp) if lp is not None else 0.0)
                )
                for lp in self.buffer.log_probs
            ]
        )
        old_values = torch.stack(
            [
                (
                    v
                    if isinstance(v, torch.Tensor)
                    else torch.tensor(float(v) if v is not None else 0.0)
                )
                for v in self.buffer.values
            ]
        ).squeeze(-1)

        # Compute GAE
        values_np = old_values.detach().cpu().numpy()
        advantages, returns = self.buffer.compute_gae(values_np, self.gamma, self.gae_lambda)

        advantages_t = torch.FloatTensor(advantages).to(self.device)
        returns_t = torch.FloatTensor(returns).to(self.device)
        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.FloatTensor(actions).to(self.device)

        # Normalize advantages
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

        total_loss = 0
        for _ in range(self.epochs):
            for start in range(0, len(states_t), self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_states = states_t[start:end]
                mb_actions = actions_t[start:end]
                mb_old_lp = old_log_probs[start:end]
                mb_adv = advantages_t[start:end]
                mb_ret = returns_t[start:end]

                features = self.policy.backbone(mb_states)

                # Current log probs
                if self.act_type == "discrete":
                    logits = self.policy.actor_head(features)
                    dist = torch.distributions.Categorical(logits=logits)
                    mb_new_lp = dist.log_prob(mb_actions.long())
                    entropy = dist.entropy().mean()
                else:
                    mean = self.policy.actor_mean(features)
                    log_std = torch.clamp(self.policy.actor_log_std(features), -20, 2)
                    std = torch.exp(log_std)
                    dist = torch.distributions.Normal(mean, std)
                    # Recover z from action
                    z = inverse_squash(mb_actions, self.action_high)
                    mb_new_lp = (dist.log_prob(z) - log_prob_correction(z)).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1).mean()

                # Clipped surrogate loss
                ratio = torch.exp(mb_new_lp - mb_old_lp.detach())
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_pred = self.policy.critic(features)
                value_loss = nn.functional.mse_loss(value_pred, mb_ret)

                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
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
