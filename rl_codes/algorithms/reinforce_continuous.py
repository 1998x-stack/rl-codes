"""REINFORCE Continuous — Monte Carlo Policy Gradient for continuous actions"""

import torch
import torch.nn as nn
import torch.optim as optim

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import RolloutBuffer
from rl_codes.core.tanh import squash, log_prob_correction


class ReinforceContinuousAgent(BaseAgent):
    """
    REINFORCE for continuous action spaces.

    Policy outputs a Gaussian distribution N(μ(s), σ²):
    - μ(s): mean network
    - σ: learnable standard deviation

    Uses tanh squashing for action bounds with log-prob Jacobian correction.
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])
        self.lr = config.get("learning_rate", 1e-2)
        self.gamma = config.get("gamma", 0.99)
        self.action_high = config.get("action_high", 1.0)

        self.policy_mean = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        self.policy_log_std = nn.Parameter(torch.zeros(self.act_dim)).to(self.device)

        self.optimizer = optim.Adam(
            list(self.policy_mean.parameters()) + [self.policy_log_std],
            lr=self.lr,
        )
        self.buffer = RolloutBuffer(config.get("buffer_size", 1000))

        self._cached_log_prob = None
        self._cached_action = None
        self._cached_raw_action = None  # pre-tanh for log_prob correction

    @property
    def update_frequency(self) -> str:
        return "per_episode"

    def reset(self):
        self.buffer.clear()
        self._cached_log_prob = None
        self._cached_action = None
        self._cached_raw_action = None

    def act(self, state, deterministic=False):
        state_t = torch.FloatTensor(state).to(self.device)

        mean = self.policy_mean(state_t)
        std = torch.exp(self.policy_log_std)
        dist = torch.distributions.Normal(mean, std)

        if deterministic:
            raw_action = mean
        else:
            raw_action = dist.sample()

        # Tanh squashing
        action_t = squash(raw_action, self.action_high)

        # Log-prob with Jacobian correction
        log_prob_base = dist.log_prob(raw_action)
        correction = log_prob_correction(raw_action)
        log_prob = (log_prob_base - correction).sum()

        self._cached_raw_action = raw_action
        self._cached_log_prob = log_prob
        self._cached_action = action_t.detach().cpu().numpy()
        return self._cached_action

    def record_reward(self, state, action, reward, done, log_prob=None, value=None):
        if log_prob is None:
            log_prob = self._cached_log_prob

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
        self._cached_raw_action = None

    def update(self, **kwargs):
        if len(self.buffer) == 0:
            return {"loss": 0.0}

        returns = self.buffer.compute_returns(self.gamma)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # Normalize returns
        if len(returns_t) > 1:
            std = returns_t.std()
            if std > 1e-8:
                returns_t = (returns_t - returns_t.mean()) / std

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

        loss = -(log_probs * returns_t).sum()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.buffer.clear()
        return {"loss": loss.item()}

    def save(self, path):
        torch.save(
            {
                "policy_mean": self.policy_mean.state_dict(),
                "policy_log_std": self.policy_log_std,
            },
            path,
        )

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy_mean.load_state_dict(ckpt["policy_mean"])
        self.policy_log_std.data = ckpt["policy_log_std"]
