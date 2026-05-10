"""REINFORCE with Baseline — Monte Carlo Policy Gradient with V(s) variance reduction"""

import torch
import torch.nn as nn
import torch.optim as optim

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import RolloutBuffer


class ReinforceBaselineAgent(BaseAgent):
    """
    REINFORCE with Value Baseline.

    Uses a separate value network to compute a baseline b(s) = V(s),
    reducing gradient variance vs vanilla REINFORCE:
        G_t' = G_t - V(s_t)
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.lr = config.get("learning_rate", 1e-2)
        self.gamma = config.get("gamma", 0.99)
        self.vf_coef = config.get("vf_coef", 0.5)

        if act_type == "discrete":
            self.policy = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        else:
            self.policy_mean = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
            self.policy_log_std = nn.Parameter(torch.zeros(self.act_dim)).to(self.device)

        self.value_net = MLP(self.obs_dim, hidden, 1).to(self.device)

        self.optimizer = optim.Adam(
            list(self.parameters()) + list(self.value_net.parameters()),
            lr=self.lr,
        )
        self.buffer = RolloutBuffer(config.get("buffer_size", 1000))

        self._cached_log_prob = None
        self._cached_action = None
        self._cached_value = None

    def parameters(self):
        if self.act_type == "discrete":
            return self.policy.parameters()
        else:
            return list(self.policy_mean.parameters()) + [self.policy_log_std]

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

        if self.act_type == "discrete":
            logits = self.policy(state_t)
            dist = torch.distributions.Categorical(logits=logits)
            if deterministic:
                action = torch.argmax(logits)
            else:
                action = dist.sample()
            self._cached_log_prob = dist.log_prob(action)
            self._cached_action = action.item()
            self._cached_value = self.value_net(state_t)
            return self._cached_action
        else:
            mean = self.policy_mean(state_t)
            std = torch.exp(self.policy_log_std)
            dist = torch.distributions.Normal(mean, std)
            if deterministic:
                action = mean
            else:
                action = dist.sample()
            self._cached_log_prob = dist.log_prob(action).sum()
            self._cached_action = action.detach().cpu().numpy()
            self._cached_value = self.value_net(state_t)
            return self._cached_action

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
            return {"loss": 0.0, "vf_loss": 0.0}

        returns = self.buffer.compute_returns(self.gamma)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # Normalize returns for stability
        if len(returns_t) > 1:
            std = returns_t.std()
            if std > 1e-8:
                returns_t = (returns_t - returns_t.mean()) / std

        # Stack values and compute advantages
        values = torch.stack(
            [
                (
                    v.squeeze()
                    if isinstance(v, torch.Tensor)
                    else torch.tensor(0.0, device=self.device)
                )
                for v in self.buffer.values
            ]
        ).to(self.device)

        advantages = returns_t - values.detach()

        # Stack log_probs
        log_probs = torch.stack(
            [
                (
                    lp
                    if isinstance(lp, torch.Tensor)
                    else torch.tensor(float(lp) if lp is not None else 0.0, device=self.device)
                )
                for lp in self.buffer.log_probs
            ]
        ).to(self.device)

        # Policy loss: -sum(log_prob * advantage)
        policy_loss = -(log_probs * advantages).sum()

        # Value loss: MSE between V(s) and return
        vf_loss = nn.functional.mse_loss(values, returns_t)

        loss = policy_loss + self.vf_coef * vf_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.buffer.clear()
        return {"loss": loss.item(), "vf_loss": vf_loss.item(), "policy_loss": policy_loss.item()}

    def save(self, path):
        torch.save(
            {
                "policy": self.policy.state_dict() if self.act_type == "discrete" else None,
                "policy_mean": (
                    self.policy_mean.state_dict() if self.act_type != "discrete" else None
                ),
                "policy_log_std": self.policy_log_std if self.act_type != "discrete" else None,
                "value_net": self.value_net.state_dict(),
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        if self.act_type == "discrete":
            self.policy.load_state_dict(ckpt["policy"])
        else:
            self.policy_mean.load_state_dict(ckpt["policy_mean"])
            self.policy_log_std.data = ckpt["policy_log_std"]
        self.value_net.load_state_dict(ckpt["value_net"])
