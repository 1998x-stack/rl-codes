"""
REINFORCE 智能体 — 蒙特卡洛策略梯度
"""

import torch
import torch.optim as optim
import numpy as np
from loguru import logger
from policy import PolicyNetwork
from config import LR, GAMMA, DEVICE


class ReinforceAgent:
    """
    REINFORCE 智能体。

    算法流程：
    1. 收集一个完整 episode 的 (log_prob, reward)
    2. 计算折扣回报 G_t = Σ γ^(k-t) · r_k
    3. 计算损失：L = -Σ G_t · log π(a_t|s_t)
    4. 梯度下降更新策略网络

    特点：
    - 纯 on-policy，只有策略网络，没有 Critic
    - 高方差（可通过加基线改进，见 reinforce_baseline）
    """

    def __init__(self, state_dim: int, action_dim: int):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
        self.policy = PolicyNetwork(state_dim, action_dim, [64, 64]).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)

        # 存储当前 episode 的 log_prob 和 reward
        self.log_probs = []
        self.rewards = []

    def select_action(self, state: np.ndarray) -> int:
        """
        根据策略采样动作，并记录 log_prob 用于后续更新。

        Args:
            state (np.ndarray): 当前状态

        Returns:
            int: 采样的动作
        """
        state_t = torch.FloatTensor(state).to(self.device)
        action, log_prob = self.policy.select_action(state_t)
        self.log_probs.append(log_prob)
        return action

    def store_reward(self, reward: float):
        """存储当前步的奖励。"""
        self.rewards.append(reward)

    def update(self):
        """
        使用当前 episode 的完整轨迹更新策略。

        计算折扣回报（从后往前）：
            G_t = r_t + γ · G_{t+1}

        损失函数：
            L = -Σ G_t · log π(a_t|s_t)
        """
        # 计算折扣回报
        returns = []
        G = 0
        for r in reversed(self.rewards):
            G = r + GAMMA * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)
        # 标准化回报（降低方差）
        if len(returns) > 1:
            std = returns.std()
            if std > 1e-8:
                returns = (returns - returns.mean()) / std

        # 计算损失
        log_probs = torch.stack(self.log_probs)
        loss = -(log_probs * returns).sum()

        # 梯度更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 清空缓存
        self.log_probs = []
        self.rewards = []

        return loss.item()

    def save(self, path: str):
        """保存模型。"""
        torch.save(self.policy.state_dict(), path)
        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        """加载模型。"""
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        logger.info(f"Model loaded from {path}")
