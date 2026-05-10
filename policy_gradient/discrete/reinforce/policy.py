"""
REINFORCE 策略网络 — 离散动作空间的分类策略
"""

import torch
import torch.nn as nn
from typing import List, Tuple


class PolicyNetwork(nn.Module):
    """
    策略网络：输入状态，输出动作的对数概率 (logits)。
    用于离散动作空间，输出 categorical distribution。

    Args:
        state_dim (int): 状态空间维度
        action_dim (int): 动作空间维度
        hidden_sizes (List[int]): 隐藏层大小列表
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_sizes: List[int]):
        super(PolicyNetwork, self).__init__()

        # 构建隐藏层
        layers = []
        input_size = state_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(input_size, h))
            layers.append(nn.ReLU())
            input_size = h

        # 输出层：映射到动作空间 logits
        layers.append(nn.Linear(input_size, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播，输出每个动作的 logits。

        Args:
            state (torch.Tensor): 状态张量，shape (batch, state_dim)

        Returns:
            torch.Tensor: 动作 logits，shape (batch, action_dim)
        """
        return self.net(state)

    def select_action(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据当前策略采样动作。

        Args:
            state (torch.Tensor): 状态张量，shape (state_dim,)

        Returns:
            action (torch.Tensor): 采样的动作，标量
            log_prob (torch.Tensor): 该动作的对数概率
        """
        logits = self.forward(state.unsqueeze(0))  # (1, action_dim)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action)
