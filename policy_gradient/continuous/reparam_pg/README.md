# Reparameterization Policy Gradient

> 重参数化技巧求导 — 低方差策略梯度

## 核心思想

将采样操作移到网络外部，使梯度可通过采样路径反向传播：
```
a = μ(s) + σ(s) · ε    where ε ~ N(0, 1)
```

这样梯度可以直接流经采样过程，**方差显著低于 score function 方法**。

## 与 REINFORCE 的区别

| | REINFORCE | Reparam PG |
|--|-----------|------------|
| 梯度路径 | ∇log π (score function) | ∇a (链式法则) |
| 方差 | 高 | 低 |
| 采样 | a ~ π(·|s) | a = f(ε; s) |

## 推荐环境

- `Pendulum-v1`
- `HalfCheetah-v4`

## 文件结构

```
reparam_pg/
├── policy.py             # 重参数化策略网络
├── reparam_agent.py
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Kingma & Welling (2014). "Auto-Encoding Variational Bayes." (VAE 中的重参数化技巧)
- Schulman et al. (2015). "Gradient Estimation Using Stochastic Computation Graphs."
