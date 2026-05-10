# GAIL — Generative Adversarial Imitation Learning

> 从专家演示中逆 RL 学习策略

## 核心思想

GAN 式的 RL：
- **Generator (Actor)**：学习策略 π(a|s)，模仿专家行为
- **Discriminator**：区分专家轨迹和 agent 轨迹
- 两者对抗训练

```
min_π max_D E[log D(s,a)] + E[log(1 - D(s,a))] - λ·H(π)
```

## 关键区别

- 不需要奖励函数（从演示中学习）
- 专家数据：(s, a) 对
- 可学习人类难以定义的复杂行为

## 推荐环境

- `HalfCheetah-v4` — 常用 benchmark
- `Humanoid-v4` — 从人类演示学习行走
- `Ant-v4`

## 文件结构

```
gail/
├── actor.py              # 策略网络 (Generator)
├── critic.py             # Critic 网络
├── discriminator.py      # 判别器网络
├── gail_agent.py         # GAIL 智能体
├── expert_data.py        # 专家数据加载
├── replay_buffer.py
├── config.py
├── train.py
└── README.md
```

## 参考文献

- Ho & Ermon (2016). "Generative Adversarial Imitation Learning."
