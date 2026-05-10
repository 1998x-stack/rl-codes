# TQC — Truncated Quantile Critics

> SAC++ — 用分位数回归 + 截断提升连续控制性能

## 核心思想

在 SAC 基础上：
1. **分位数回归**：学习 Q 值分布而非单点估计
2. **多 Critic**：使用 N > 2 个 Critic
3. **截断**：丢弃最高估的几个 Q 值，只保留最低的

```
Q_target = r + γ · (Σ Q_i(s', a') / K)  where K = N - top_k
```

## 与 SAC 的关系

SAC 使用双 Critic + 最大熵，TQC 在此基础上：
- 增加 Critic 数量
- 学习 Q 分布（更丰富的不确定性信息）
- 截断最高估值（缓解函数近似误差）

## 推荐环境

- `HalfCheetah-v4`
- `Humanoid-v4`
- `Ant-v4`

## 文件结构

```
tqc/
├── actor.py              # 高斯策略网络
├── critic.py             # 分位数 Q 网络 (多个 Critic)
├── tqc_agent.py          # TQC 智能体
├── replay_buffer.py
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Akimov et al. (2021). "Continuous Control with Action Quantization from Expert Demonstrations."
- Dabney et al. (2018). "Distributional Reinforcement Learning with Quantile Regression." (QR-DQN)
