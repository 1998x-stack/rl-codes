# Rainbow

> DQN 全技能合一

## 核心思想

将 6 种 DQN 改进整合到一个算法：

| # | 改进 | 作用 |
|---|------|------|
| 1 | **Double Q-Learning** | 缓解过高估计 |
| 2 | **Prioritized Replay** | 按 TD-error 采样 |
| 3 | **Dueling Networks** | 解耦 V(s) + A(s,a) |
| 4 | **Multi-step Learning** | n 步回报 |
| 5 | **Noisy Nets** | 参数化噪声探索 |
| 6 | **Distributional RL** | 学习 Q 值分布 (C51) |

## 推荐环境

- `ALE/Breakout-v5` — Rainbow 原始论文环境
- `ALE/Pong-v5` — 快速验证
- `LunarLander-v3` — Box2D 环境测试

## 文件结构

```
rainbow/
├── model.py              # Rainbow 网络 (Dueling + Noisy + Distributional)
├── rainbow_agent.py      # 完整 Rainbow 智能体
├── replay_buffer.py      # Prioritized Experience Replay
├── noisy_linear.py       # Noisy Linear 层
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Hessel et al. (2018). "Rainbow: Combining Improvements in Deep Reinforcement Learning."
