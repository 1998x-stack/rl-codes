# Actor-Critic

策略网络 (Actor) 和价值网络 (Critic) 联合学习。

- Actor 负责输出动作分布
- Critic 负责评估动作价值
- Critic 降低 Actor 梯度方差，是 RL 最主流范式

> `discrete/` — ⬜ 待实现 (Discrete SAC, Discrete PPO, A2C)
> `continuous/` — ✅ SAC v2, ✅ PPO, ⚠️ SAC v1 (待修复)
