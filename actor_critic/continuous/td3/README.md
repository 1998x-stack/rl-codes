# TD3 — Twin Delayed DDPG

> DDPG++ — 解决 DDPG 的三个核心问题

## 核心问题与解决

| DDPG 问题 | TD3 解决 |
|-----------|---------|
| Q 过高估计 | **双 Critic** (取 min) |
| 策略过拟合 | **延迟策略更新** (Critic 更新 2 次，Actor 更新 1 次) |
| 确定性策略脆弱 | **目标策略平滑** (加噪声) |

## 算法流程

```
for each step:
    1. 选择动作: a = μ(s) + noise
    2. Critic 更新 (用两个 Critic 取 min)
    3. 延迟更新 Actor (每 d 步)
    4. 延迟更新 Target (每 d 步)
```

## 推荐环境

- `HalfCheetah-v4` — TD3 表现最佳的环境
- `Walker2d-v4`
- `Ant-v4`
- `Humanoid-v4`

## 文件结构

```
td3/
├── actor.py              # 确定性策略网络
├── critic.py             # 双 Q 网络
├── td3_agent.py          # 延迟更新 + 噪声平滑
├── replay_buffer.py
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Fujimoto et al. (2018). "Addressing Function Approximation Error in Actor-Critic Methods."
