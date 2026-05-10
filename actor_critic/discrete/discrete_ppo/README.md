# Discrete PPO

> PPO 适配离散动作环境

## 核心思想

与连续版 PPO 相同的核心算法：
- **Clipped Surrogate Loss**：限制策略更新幅度
- **GAE**：广义优势估计
- 区别在于策略网络输出 **categorical distribution** 而非 Gaussian

## 推荐环境

- `CartPole-v1` — 快速验证
- `LunarLander-v3` — 经典离散测试
- `ALE/Breakout-v5` — Atari 标杆
- `ALE/Pong-v5` — Atari 入门

## 文件结构

```
discrete_ppo/
├── policy.py             # Actor (categorical) + Critic
├── discrete_ppo.py       # PPO 更新逻辑 (clip + GAE)
├── rollout_buffer.py     # 滚动缓冲区
├── config.py
├── train.py
└── README.md
```
