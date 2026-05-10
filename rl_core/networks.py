"""Network Modules — 共享网络架构"""

import torch
import torch.nn as nn
from typing import List, Tuple


class MLP(nn.Module):
    """
    Multi-Layer Perceptron with configurable hidden layers.

    Args:
        input_dim: input feature dimension
        hidden_sizes: list of hidden layer sizes, e.g. [256, 256]
        output_dim: output feature dimension
        activation: activation function name ("relu" or "tanh")
    """

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: List[int],
        output_dim: int,
        activation: str = "relu",
    ):
        super().__init__()
        layers = []
        in_size = input_dim
        act_fn = nn.ReLU if activation == "relu" else nn.Tanh

        for h in hidden_sizes:
            layers.append(nn.Linear(in_size, h))
            layers.append(act_fn())
            in_size = h

        layers.append(nn.Linear(in_size, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActorCriticNet(nn.Module):
    """
    Shared backbone Actor-Critic network.

    Uses a shared feature extractor with separate actor and critic heads.
    Supports both discrete and continuous actions.

    Args:
        obs_dim: observation dimension
        act_dim: action dimension (or number of discrete actions)
        act_type: "discrete" or "continuous"
        hidden_sizes: shared backbone hidden sizes
        action_high: for continuous actions, the max action value
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        act_type: str,
        hidden_sizes: List[int] = [64, 64],
        action_high: float = 1.0,
    ):
        super().__init__()
        self.act_type = act_type
        self.action_high = action_high

        # Shared backbone
        self.backbone = MLP(obs_dim, hidden_sizes, hidden_sizes[-1])

        # Actor head
        if act_type == "discrete":
            self.actor_head = nn.Linear(hidden_sizes[-1], act_dim)
        else:
            self.actor_mean = nn.Linear(hidden_sizes[-1], act_dim)
            self.actor_log_std = nn.Linear(hidden_sizes[-1], act_dim)

        # Critic head
        self.critic_head = nn.Linear(hidden_sizes[-1], 1)

    def forward(self, state: torch.Tensor):
        """Run through backbone, return actor and critic outputs."""
        features = self.backbone(state)
        return self._actor(features), self.critic(features)

    def _actor(self, features: torch.Tensor):
        if self.act_type == "discrete":
            return self.actor_head(features)  # logits
        else:
            mean = self.actor_mean(features)
            log_std = torch.clamp(self.actor_log_std(features), -20, 2)
            return mean, log_std

    def critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.critic_head(features).squeeze(-1)

    def act(self, state: torch.Tensor):
        """
        Sample an action from the policy.

        Returns:
            discrete: (action_int, log_prob)
            continuous: (action_tensor, log_prob)
        """
        features = self.backbone(state)

        if self.act_type == "discrete":
            logits = self.actor_head(features)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            return action.item(), dist.log_prob(action)
        else:
            mean, log_std = self.actor_mean(features), torch.clamp(
                self.actor_log_std(features), -20, 2
            )
            std = torch.exp(log_std)
            dist = torch.distributions.Normal(mean, std)
            z = dist.rsample()
            # Tanh squashing
            action = torch.tanh(z) * self.action_high
            # Log-prob correction
            correction = torch.log(1 - torch.tanh(z).pow(2) + 1e-6).sum(dim=-1, keepdim=True)
            log_prob = (dist.log_prob(z) - correction).sum(dim=-1, keepdim=True)
            return action, log_prob


class CNN(nn.Module):
    """
    Convolutional network for image observations (Atari).

    Args:
        output_dim: final feature dimension after conv + fc layers
    """

    def __init__(self, output_dim: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 8, stride=4, padding=0),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=0),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1, padding=0),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Output size for (3, 210, 160) input: 64 * 7 * 7
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, 3, 210, 160) or (3, 210, 160)
        if x.dim() == 3:
            x = x.unsqueeze(0)
        # Normalize to [0, 1]
        x = x.float() / 255.0
        return self.fc(self.conv(x))
