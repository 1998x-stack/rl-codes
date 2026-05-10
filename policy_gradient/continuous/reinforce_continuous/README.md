# REINFORCE Continuous

> 蒙特卡洛策略梯度 — 连续动作版本

## 核心思想

策略输出高斯分布 π(a|s) = N(μ(s), σ²)：
- μ(s)：均值网络
- σ：标准差（可学习或固定）

梯度通过采样动作计算：
```
∇J(θ) = E[Σ γ^t · G_t · ∇log π(a_t|s_t; θ)]
```

## 推荐环境

- `Pendulum-v1` — 最简单的连续环境
- `MountainCarContinuous-v0`

## 文件结构

```
reinforce_continuous/
├── policy.py             # 高斯策略网络 (μ, σ)
├── reinforce_continuous_agent.py
├── config.py
├── train.py
└── README.md
```
