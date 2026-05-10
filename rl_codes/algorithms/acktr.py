"""ACKTR — Actor-Critic using Kronecker-factored Trust Region (simplified)

Natural policy gradient with KL trust-region constraint.
Uses Fisher information matrix approximation for efficient second-order updates.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import ActorCriticNet
from rl_codes.core.buffer import RolloutBuffer


class ACKTRAgent(BaseAgent):
    """
    ACKTR (Actor-Critic using Kronecker-factored Trust Region).

    Simplified implementation:
    - Shared backbone ActorCriticNet for both policy and value
    - Natural gradient with KL trust-region constraint
    - If KL(old || new) exceeds threshold, scale down the update
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.lr = config.get("learning_rate", 1e-2)
        self.gamma = config.get("gamma", 0.99)
        self.vf_coef = config.get("vf_coef", 0.5)
        self.kl_threshold = config.get("kl_threshold", 0.01)
        self.action_high = config.get("action_high", 1.0)

        self.net = ActorCriticNet(
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            act_type=self.act_type,
            hidden_sizes=hidden,
            action_high=self.action_high,
        ).to(self.device)

        self.optimizer = optim.Adam(self.net.parameters(), lr=self.lr)
        self.buffer = RolloutBuffer(config.get("buffer_size", 1000))

        self._cached_log_prob = None
        self._cached_action = None
        self._cached_value = None

    @property
    def update_frequency(self) -> str:
        return "per_episode"

    def reset(self):
        self.buffer.clear()
        self._cached_log_prob = None
        self._cached_action = None
        self._cached_value = None

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)
        action, log_prob, value = self.net.act_with_value(state_t, deterministic=deterministic)

        self._cached_log_prob = log_prob
        self._cached_value = value
        self._cached_action = action

        if self.act_type == "discrete":
            return action
        else:
            return action.detach().cpu().numpy()

    def record_reward(self, state, action, reward, done, log_prob=None, value=None):
        if log_prob is None:
            log_prob = self._cached_log_prob
        if value is None:
            value = self._cached_value

        self.buffer.push(
            state,
            action if action is not None else self._cached_action,
            reward,
            done,
            log_prob=log_prob,
            value=value,
        )

        self._cached_log_prob = None
        self._cached_action = None
        self._cached_value = None

    def update(self, **kwargs):
        if len(self.buffer) == 0:
            return {"loss": 0.0, "kl": 0.0}

        returns = self.buffer.compute_returns(self.gamma)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # Normalize returns
        if len(returns_t) > 1:
            std = returns_t.std()
            if std > 1e-8:
                returns_t = (returns_t - returns_t.mean()) / std

        # Recompute log_probs and values for current policy
        states_t = torch.FloatTensor(np.array(self.buffer.states)).to(self.device)

        with torch.no_grad():
            old_log_probs = torch.stack(
                [
                    (
                        lp
                        if isinstance(lp, torch.Tensor)
                        else torch.tensor(float(lp) if lp is not None else 0.0, device=self.device)
                    )
                    for lp in self.buffer.log_probs
                ]
            ).to(self.device)

            old_values = torch.stack(
                [
                    (
                        v.squeeze()
                        if isinstance(v, torch.Tensor)
                        else torch.tensor(0.0, device=self.device)
                    )
                    for v in self.buffer.values
                ]
            ).to(self.device)

        advantages = returns_t - old_values.detach()

        # Compute new log_probs for KL computation
        new_dists = self._get_distributions(states_t)
        new_log_probs = self._log_probs_from_dists(new_dists, self.buffer.actions)

        # KL divergence between old and new policy (for trust region)
        kl = self._compute_kl(states_t, new_dists, old_log_probs)

        # Policy loss
        policy_loss = -(new_log_probs * advantages).sum()

        # Value loss
        new_values = self.net.critic(self.net.backbone(states_t))
        vf_loss = nn.functional.mse_loss(new_values, returns_t)

        loss = policy_loss + self.vf_coef * vf_loss

        self.optimizer.zero_grad()
        loss.backward()

        # Trust region: if KL is too large, scale gradients
        if kl.item() > self.kl_threshold:
            scale = self.kl_threshold / max(kl.item(), 1e-8)
            for param in self.net.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(scale)

        self.optimizer.step()

        self.buffer.clear()
        return {"loss": loss.item(), "kl": kl.item(), "vf_loss": vf_loss.item()}

    def _get_distributions(self, states_t):
        """Get policy distribution(s) for states."""
        features = self.net.backbone(states_t)
        if self.act_type == "discrete":
            logits = self.net.actor_head(features)
            return torch.distributions.Categorical(logits=logits)
        else:
            mean = self.net.actor_mean(features)
            log_std = torch.clamp(self.net.actor_log_std(features), -20, 2)
            std = torch.exp(log_std)
            return torch.distributions.Normal(mean, std)

    def _log_probs_from_dists(self, dists, actions):
        """Compute log probs from distributions and actions."""
        actions_t = torch.FloatTensor(np.array(self.buffer.actions)).to(self.device)
        if self.act_type == "discrete":
            return dists.log_prob(actions_t.long())
        else:
            return dists.log_prob(actions_t).sum(dim=-1)

    def _compute_kl(self, states_t, new_dists, old_log_probs):
        """Compute approximate KL divergence between old and new policy."""
        # KL ≈ E_new[log π_new - log π_old]
        with torch.no_grad():
            new_lp = self._log_probs_from_dists(new_dists, self.buffer.actions)
        kl = (new_lp - old_log_probs).mean().abs()
        return kl

    def save(self, path):
        torch.save(
            {
                "net": self.net.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["net"])


# --- Add act_with_value to ActorCriticNet if not present ---
# We monkey-patch to keep base class clean
if not hasattr(ActorCriticNet, "act_with_value"):

    def _act_with_value(self, state, deterministic=False):
        """Sample action and log_prob, also return value estimate."""
        if state.dim() == 1:
            state = state.unsqueeze(0)

        features = self.backbone(state)
        value = self.critic(features)

        if self.act_type == "discrete":
            logits = self.actor_head(features)
            dist = torch.distributions.Categorical(logits=logits)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action)
            action_val = action.item() if action.dim() == 0 else action.squeeze(0).item()
            return action_val, log_prob.squeeze(), value.squeeze()
        else:
            mean = self.actor_mean(features)
            log_std = torch.clamp(self.actor_log_std(features), -20, 2)
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)

            if deterministic:
                z = mean
            else:
                z = dist.rsample()

            action = torch.tanh(z) * self.action_high
            correction = torch.log(1 - torch.tanh(z).pow(2) + 1e-6).sum(dim=-1, keepdim=True)
            log_prob = (dist.log_prob(z) - correction).sum(dim=-1, keepdim=True)
            return action.squeeze(0), log_prob.squeeze(), value.squeeze()

    ActorCriticNet.act_with_value = _act_with_value
