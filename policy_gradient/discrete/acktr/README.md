# ACKTR

> Actor-Critic using Kronecker-factorized Trust Region

## 核心思想

用自然策略梯度 (Natural Policy Gradient) 替代普通梯度，
通过 Kronecker 近似 Fisher 信息矩阵，实现高效的二阶优化。

## 关键特性

- 使用 TRPO 的信任区域思想
- Kronecker 分解降低计算复杂度
- 同时适用于离散和连续动作

## 推荐环境

- `CartPole-v1`
- `HalfCheetah-v4`

## 文件结构

```
acktr/
├── policy.py             # 策略网络
├── value.py              # 价值网络
├── acktr_agent.py        # K-FAC 优化器 + 智能体
├── kfac.py               # Kronecker-factored 近似
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Wu et al. (2017). "Scalable Trust-Region Method for Deep Reinforcement Learning using Kronecker-Factored Approximation."
