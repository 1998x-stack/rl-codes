# REINFORCE with Baseline

> 策略梯度 + 状态价值基线，降低方差

## 核心思想

在 REINFORCE 基础上引入**基线** b(s)，降低梯度估计方差：
```
∇J(θ) = E[Σ γ^t · (G_t - b(s_t)) · ∇log π(a_t|s_t; θ)]
```

通常取 b(s) = V(s)，用另一个网络学习状态价值。

## 与纯 REINFORCE 的区别

- 额外维护一个 **Value Network** 学习 V(s)
- 但不用于决策（不是 Actor-Critic）
- 仅作为基线减少方差

## 推荐环境

- `CartPole-v1`
- `LunarLander-v3`

## 文件结构

```
reinforce_baseline/
├── policy.py             # 策略网络
├── value.py              # 价值基线网络
├── reinforce_baseline_agent.py
├── replay_buffer.py
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Sutton & Barto (2018). "Reinforcement Learning: An Introduction", Chapter 13.
