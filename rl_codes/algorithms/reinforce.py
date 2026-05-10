"""REINFORCE — Monte Carlo Policy Gradient (refactored with rl_core)"""

import torch
import torch.nn as nn
import torch.optim as optim

from rl_codes.core.agent import BaseAgent
from rl_codes.core.networks import MLP
from rl_codes.core.buffer import RolloutBuffer


class ReinforceAgent(BaseAgent):
    """
    REINFORCE (Monte Carlo Policy Gradient).

    Only policy network, no critic.
    Uses discounted returns with optional normalization.

    Usage pattern:
        action, info = agent.act(state)      # returns (action, log_prob)
        # ... env.step(action) ...
        agent.record_reward(reward, done)     # stores with cached log_prob
    """

    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)

        hidden = config.get("hidden_sizes", [64, 64])

        if act_type == "discrete":
            self.policy = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
        else:
            # Continuous: output mean and log_std
            self.policy_mean = MLP(self.obs_dim, hidden, self.act_dim).to(self.device)
            self.policy_log_std = nn.Parameter(torch.zeros(self.act_dim)).to(self.device)

        self.optimizer = optim.Adam(self.parameters(), lr=config.get("learning_rate", 1e-2))
        self.gamma = config.get("gamma", 0.99)
        self.buffer = RolloutBuffer(config.get("buffer_size", 1000))

        # Internal cache for log_prob between act() and record_reward()
        self._cached_log_prob = None
        self._cached_action = None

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

    def act(self, state, deterministic=False):
        """
        Select action. Caches log_prob internally for later use in record_reward().

        Returns:
            action: int (discrete) or np.ndarray (continuous)
        """
        state_t = torch.FloatTensor(state).to(self.device)

        if self.act_type == "discrete":
            logits = self.policy(state_t)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            self._cached_log_prob = dist.log_prob(action)
            self._cached_action = action.item()
            return self._cached_action
        else:
            mean = self.policy_mean(state_t)
            std = torch.exp(self.policy_log_std)
            dist = torch.distributions.Normal(mean, std)
            action = dist.sample()
            self._cached_log_prob = dist.log_prob(action).sum()
            self._cached_action = action.detach().cpu().numpy()
            return self._cached_action

    def record_reward(self, state, action, reward, done, log_prob=None, value=None):
        """
        Record reward for the previously selected action.
        Uses cached log_prob if not provided.
        """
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

        # Clear cache after recording
        self._cached_log_prob = None
        self._cached_action = None

    def update(self, **kwargs):
        if len(self.buffer) == 0:
            return {"loss": 0.0}

        # Compute discounted returns
        returns = self.buffer.compute_returns(self.gamma)
        returns_t = torch.FloatTensor(returns).to(self.device)

        # Normalize
        if len(returns_t) > 1:
            std = returns_t.std()
            if std > 1e-8:
                returns_t = (returns_t - returns_t.mean()) / std

        # Stack log_probs (ensure all are tensors)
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
        if self.act_type == "discrete":
            torch.save(self.policy.state_dict(), path)
        else:
            torch.save(
                {
                    "policy_mean": self.policy_mean.state_dict(),
                    "policy_log_std": self.policy_log_std,
                },
                path,
            )

    def load(self, path):
        if self.act_type == "discrete":
            self.policy.load_state_dict(torch.load(path, map_location=self.device))
        else:
            ckpt = torch.load(path, map_location=self.device)
            self.policy_mean.load_state_dict(ckpt["policy_mean"])
            self.policy_log_std.data = ckpt["policy_log_std"]
