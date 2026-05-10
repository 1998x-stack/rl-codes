# Discrete SAC

> SAC 适配离散动作环境

## 核心思想

将 SAC 的最大熵框架扩展到离散动作：
- **Actor** 输出每个动作的概率分布 π(·|s)
- **Critic** 学习离散动作的 Q(s,a)
- 通过重参数化或 Gumbel-Softmax 实现梯度流

关键区别：不再输出 (μ, σ)，而是直接输出 action probabilities。

## 推荐环境

- `CartPole-v1`
- `LunarLander-v3`
- `ALE/Breakout-v5`

## 文件结构

```
discrete_sac/
├── actor.py              # 离散策略网络 (输出 action probs)
├── critic.py             # Q 网络
├── discrete_sac_agent.py # 离散 SAC 智能体
├── replay_buffer.py
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Christodoulou (2019). "Soft Actor-Critic for Discrete Action Settings."
