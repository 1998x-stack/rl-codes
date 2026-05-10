# Value-Based

只学习价值函数 Q(s,a) 或 V(s)，策略通过 argmax 隐式获得。

- off-policy，可复用经验
- 离散动作天然适配
- 连续动作需要特殊处理 (NAF 等)

> `discrete/dqn/` — ✅ DQN on CartPole-v1
> `continuous/` — ⬜ 待实现
