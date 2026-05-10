# HER — Hindsight Experience Replay

> 稀疏奖励环境中的经验回放增强

## 核心思想

在稀疏奖励环境中，大多数转移的奖励为 0。HER 的洞察是：
> **即使没达到目标，也达到了"别的目标"**

通过**事后重标记** (hindsight relabeling)，将未成功的经验重新标记为成功的经验。

```
# 实际目标: reach(point_A), reward=0 (失败)
# 事后重新标记: reached(point_B) → reward=100 (成功!)
```

## 关键机制

1. 记录实际达到的状态 s_g
2. 随机采样虚拟目标 g' = f(s_t, g)
3. 用新目标重新计算奖励并存储

## 推荐环境

- `Pusher-v5` — 推物到目标位置
- `Reacher-v5` — 到达目标位置
- `FetchReach-v2` (需 gymnasium-robotics)

## 文件结构

```
her/
├── actor.py              # 策略网络 (状态 + 目标 → 动作)
├── critic.py             # Q 网络
├── her_agent.py          # HER 经验回放
├── replay_buffer.py      # 支持重标记的回放
├── goal_generator.py     # 虚拟目标生成
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Andrychowicz et al. (2017). "Hindsight Experience Replay."
