# A2C — Advantage Actor-Critic

> 同步多环境的 Actor-Critic

## 核心思想

多个并行环境同步收集数据，计算**优势函数** A(s,a) = Q(s,a) - V(s) 更新策略。

- **Actor**：输出动作分布 π(a|s)
- **Critic**：估计状态价值 V(s)
- **Advantage**：A = R - V，衡量动作比平均好多少

## 与 A3C 的区别

A2C 是**同步**版，A3C 是**异步**版。实践中 A2C 通常更高效（避免 GPU 空闲）。

## 推荐环境

| 离散 | 连续 |
|------|------|
| `CartPole-v1` | `Pendulum-v1` |
| `ALE/Pong-v5` | `HalfCheetah-v4` |
| `LunarLander-v3` | `Humanoid-v4` |

## 文件结构

```
a2c/
├── policy.py             # Actor + Critic 网络
├── a2c_agent.py          # 优势估计 + 策略更新
├── rollout_buffer.py     # 滚动缓冲区
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Mnih et al. (2016). "Asynchronous Methods for Deep Reinforcement Learning." (A3C 论文，A2C 为其同步变体)
