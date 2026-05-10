# RL 算法分类体系

> 按学习范式分为三大类：**纯 Value**（策略隐式）→ **纯策略梯度**（只有 Actor）→ **Actor-Critic**（联合学习）
> 再按动作空间细分为 **discrete**（离散）和 **continuous**（连续）

---

## 1️⃣ Value-Based（纯价值函数）

只学习 Q(s,a) 或 V(s)，策略通过 ε-greedy / argmax **隐式** 获得。

| 算法 | 离散 | 连续 | 核心思想 |
|------|------|------|---------|
| **Q-Learning** | ✅ | ❌ | 表格/近似 Q 值迭代 |
| **SARSA** | ✅ | ❌ | on-policy Q 值学习 |
| **DQN** | ✅ | ❌ | 深度 Q 网络 + replay buffer + target net |
| **Double DQN** | ✅ | ❌ | 解耦选择与评估，缓解过高估计 |
| **Dueling DQN** | ✅ | ❌ | Q(s,a) = V(s) + A(s,a) 解耦 |
| **Prioritized Replay DQN** | ✅ | ❌ | 按 TD-error 优先级采样 |
| **C51 (Categorical DQN)** | ✅ | ❌ | 学习 Q 值的概率分布而非单值 |
| **Rainbow** | ✅ | ❌ | DQN 全技能合一（上述所有改进） |
| **NAF** | ❌ | ✅ | 标准化优势函数，将 Q 分解为 V+A |
| **QR-DQN** | ✅ | ❌ | 分位数回归学习 Q 分布 |

**你已有的代码：**
- ✅ `value_based/discrete/dqn/` — 你自己的 DQN 实现（CartPole-v1）
- ⬜ 其余待实现

**参考资料：**
- `spinningup/spinup/algos/pytorch/` — 官方参考实现
- `Deep-Reinforcement-Learning-Hands-On/` Ch6-7 — Q-Learning, DQN, Double DQN
- `EasyRL/06_深度_Q_网络/`, `07_深度_Q_网络进阶技巧/`
- `rlpack/agents/qlearning/`, `rlpack/agents/rainbow/`
- `RL-Adventure-2/` — 各种 DQN 变体 notebook

---

## 2️⃣ Policy Gradient（纯策略梯度）

只学习策略网络 π(a|s)，**没有 Critic 网络**，用蒙特卡洛回报估计梯度。

| 算法 | 离散 | 连续 | 核心思想 |
|------|------|------|---------|
| **REINFORCE** | ✅ | ✅ | 蒙特卡洛策略梯度，∇J = E[G·∇logπ] |
| **REINFORCE + Baseline** | ✅ | ✅ | 减去 V(s) 基线降低方差 |
| **REPARAMETERIZATION PG** | ❌ | ✅ | 重参数化技巧求导，低方差 |
| **ACKTR** | ✅ | ✅ | 自然策略梯度 + Kronecker 近似 |

**你已有的代码：**
- ⬜ 全部待实现（当前 repo 中没有纯 PG 实现）

**参考资料：**
- `spinningup/spinup/algos/pytorch/vpg/` — Vanilla Policy Gradient 参考
- `Deep-Reinforcement-Learning-Hands-On/` Ch9 — REINFORCE, REINFORCE+Baseline, PG
- `EasyRL/04_策略梯度/`
- `rlpack/agents/reinforce/`
- `RL-Adventure-2/1.actor-critic.ipynb`（前半部分）

---

## 3️⃣ Actor-Critic（策略 + 价值联合学习）

**Actor**（策略网络）输出动作，**Critic**（价值网络）评估动作，两者联合更新。这是 RL 最主流范式。

### 3.1 On-Policy（采样与更新同策略）

| 算法 | 离散 | 连续 | 核心思想 |
|------|------|------|---------|
| **A2C** | ✅ | ✅ | Advantage Actor-Critic，同步多环境 |
| **A3C** | ✅ | ✅ | 异步多 worker，梯度聚合 |
| **PPO** | ✅ | ✅ | Clipped surrogate loss + GAE |
| **TRPO** | ✅ | ✅ | Trust Region 约束，KL 散度限制 |
| **ACER** | ✅ | ❌ | Actor-Critic with Experience Replay |

### 3.2 Off-Policy（采样与更新可不同策略）

| 算法 | 离散 | 连续 | 核心思想 |
|------|------|------|---------|
| **DDPG** | ❌ | ✅ | 确定性策略梯度 + Actor-Critic |
| **TD3** | ❌ | ✅ | DDPG++：双 Critic + 延迟更新 + 噪声 |
| **SAC** | ✅ | ✅ | 最大熵 Actor-Critic，自动温度调节 |
| **TQC** | ❌ | ✅ | Truncated Quantile Critics，SAC++ |
| **GAIL** | ✅ | ✅ | 逆 RL，从专家演示学习 |
| **HER** | ❌ | ✅ | Hindsight Experience Replay |

### Multi-Agent Actor-Critic

| 算法 | 核心思想 |
|------|---------|
| **MAPPO** | 多智能体 PPO |
| **MADDPG** | 多智能体 DDPG |
| **QMIX** | 混合 Q 值网络 |

**你已有的代码：**
- ✅ `actor_critic/continuous/ppo/` — PPO on Humanoid-v4（gym 旧 API，有 10 个 checkpoint）
- ✅ `actor_critic/continuous/sac/` — SAC on Humanoid-v5（gymnasium 新 API，推荐）
- ⚠️ `actor_critic/continuous/sac_v1/` — 旧版 SAC，ActorNetwork 类缺失

**参考资料：**
- `spinningup/spinup/algos/pytorch/` — ppo, sac, td3, ddpg, trpo, vpg
- `Deep-Reinforcement-Learning-Hands-On/` Ch10-15 — A2C, A3C, DDPG, TRPO, PPO, ACKTR
- `EasyRL/05_近端策略优化/`, `09_演员_评论员算法/`, `12_深度确定性策略梯度/`
- `rlpack/agents/` — a2c, ddpg, mppo, ppo, sac, td3, tqc, trpo
- `RL-Adventure-2/` — actor-critic, GAE, PPO, ACER, DDPG, TD3, SAC, GAIL, HER
- `Mava/` — 多智能体框架

---

## 📊 算法演进路线图

```
Policy Gradient (1992)
    │
    ├──→ REINFORCE + Baseline
    │        │
    │        └──→ Actor-Critic (1990s)
    │                 │
    │                 ├──→ A2C / A3C ──→ PPO / TRPO
    │                 │
    │                 └──→ DDPG ──→ TD3
    │                          │
    │                          └──→ SAC ──→ TQC
    │
    └──→ 离散：A2C/A3C ──→ Discrete PPO / Discrete SAC
              │
              └──→ Continuous：DDPG ──→ TD3/SAC

Value-Based (1989)
    │
    ├──→ Q-Learning ──→ DQN ──→ Double/Dueling/Prioritized
    │                                      │
    │                                      └──→ Rainbow
    │
    └──→ Continuous：NAF / QR-DQN
```

---

## 🏷️ 关键概念对照

| 维度 | Value-Based | Policy-Only | Actor-Critic |
|------|------------|-------------|--------------|
| 学什么 | Q(s,a) 或 V(s) | π(a|s) | π(a|s) + Q(s,a) 或 V(s) |
| 网络数 | 1 (Q-net) | 1 (Policy net) | 2+ (Actor + Critic) |
| 策略获取 | argmax Q（隐式） | 直接输出（显式） | 直接输出（显式） |
| 方差 | 低 | 高 | 中 |
| 偏差 | 高（自举） | 低（蒙特卡洛） | 中 |
| 数据效率 | off-policy | on-policy | 两者皆可 |
| 适用场景 | 离散动作 | 理论教学 | 通用，最主流 |
