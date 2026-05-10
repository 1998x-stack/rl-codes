# DDPG — Deep Deterministic Policy Gradient

> Actor-Critic for Continuous Action Spaces

## 核心思想

将 DQN 扩展到连续动作空间，使用**确定性策略**：
- **Actor**：确定性映射 μ(s) → a
- **Critic**：Q(s, a) 评估
- **Target Network**：Actor' + Critic' 稳定训练

## 关键机制

```
Critic Loss:  L = E[(Q(s,a) - y)²]  where y = r + γ·Q'(s', μ'(s'))
Actor Loss:   J = E[Q(s, μ(s))]     (直接最大化 Q 值)
```

## 推荐环境

- `Pendulum-v1` — 最简单的连续环境
- `HalfCheetah-v4` — 连续控制标杆
- `Humanoid-v4` — 高维复杂环境

## 文件结构

```
ddpg/
├── actor.py              # 确定性策略网络
├── critic.py             # Q 网络
├── ddpg_agent.py         # 智能体 + target networks
├── replay_buffer.py
├── noise.py              # OU 噪声过程
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Lillicrap et al. (2016). "Continuous Control with Deep Reinforcement Learning."
