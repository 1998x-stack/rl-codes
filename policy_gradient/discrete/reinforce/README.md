# REINFORCE

> 蒙特卡洛策略梯度 — 最纯粹的策略梯度算法

## 核心思想

直接优化策略 π(a|s)，通过蒙特卡洛回报估计梯度：
```
∇J(θ) = E[Σ γ^t · G_t · ∇log π(a_t|s_t; θ)]
```

只有策略网络，**没有 Critic**，没有基线。

## 算法流程

```
for each episode:
    1. 用 π(a|s;θ) 采样完整轨迹 τ = {(s₀,a₀,r₀), ...}
    2. 计算折扣回报 G_t = Σ γ^(k-t) · r_k
    3. 计算损失 L = -Σ G_t · log π(a_t|s_t;θ)
    4. θ ← θ + α · ∇L
```

## 文件结构

```
reinforce/
├── policy.py              # 策略网络 (state → categorical distribution)
├── reinforce_agent.py     # 智能体 (MC 回报 + 梯度更新)
├── config.py              # 超参数
├── train.py               # 训练脚本
├── utils.py               # 可视化工具
├── run.sh                 # 一键启动
└── requirements.txt
```

## 运行

```bash
cd policy_gradient/discrete/reinforce
python train.py
```

## 超参数

| 参数 | 值 |
|------|-----|
| LR | 1e-2 |
| γ | 0.99 |
| Hidden | [64, 64] |
| MAX_EPISODES | 1000 |

## ⚠️ 已知行为

纯 REINFORCE 在 CartPole-v1 上**很难稳定收敛**。这是算法固有特性：

- 蒙特卡洛回报的**方差极高**
- 前几百轮可能有学习迹象 (avg 50-100)，但随后**灾难性遗忘**
- 这是引入 **Baseline** 和 **Actor-Critic** 的核心动机

**这不是代码 bug，而是算法限制。** 要看到稳定收敛，请使用：

```
policy_gradient/discrete/reinforce_baseline/   ← 下一步
```

## 优缺点

| 优点 | 缺点 |
|------|------|
| 算法最简单 | 高方差 |
| 纯 on-policy | 需要完整 episode |
| 策略梯度理论基础 | 采样效率低 |
| 无价值函数 | 难以收敛 |

## 下一步

- → **REINFORCE + Baseline**: 加入 V(s) 基线降低方差
- → **Actor-Critic**: 用 Critic 替代蒙特卡洛回报

## 参考文献

- Williams (1992). "Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning."
- Sutton & Barto (2018). "Reinforcement Learning: An Introduction", Chapter 13.
