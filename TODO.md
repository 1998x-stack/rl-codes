# RL Algorithms TODO — 实现清单

> 按策略维度 (3) × 动作空间 (2) 的 2×3 矩阵组织
> ✅ = 已完成 | ⬜ = 待实现 | 🔄 = 进行中 | ❌ = 有 bug

---

## 1️⃣ Value-Based (只学 Q/Value，策略隐式)

### discrete

- [x] **DQN** — `rl_algorithms/dqn.py` ✅
- [x] **Double DQN** — `rl_algorithms/double_dqn.py` ✅
- [x] **Dueling DQN** — `rl_algorithms/dueling_dqn.py` ✅
- [x] **C51** (Categorical DQN) — `rl_algorithms/c51.py` ✅
- [x] **Rainbow** — `rl_algorithms/rainbow.py` ✅

### continuous

- [x] **NAF** — `rl_algorithms/naf.py` ✅

---

## 2️⃣ Policy Gradient (只学策略 π，无价值估计)

### discrete

- [x] **REINFORCE** — `rl_algorithms/reinforce.py` ✅
- [x] **REINFORCE + Baseline** — `rl_algorithms/reinforce_baseline.py` ✅
- [x] **ACKTR** — `rl_algorithms/acktr.py` ✅

### continuous

- [x] **REINFORCE Continuous** — `rl_algorithms/reinforce_continuous.py` ✅
- [x] **Reparam PG** — `rl_algorithms/reparam_pg.py` ✅

---

## 3️⃣ Actor-Critic (策略 + 价值联合学习)

### discrete

- [x] **A2C** — `rl_algorithms/a2c.py` ✅
- [x] **A3C** — `rl_algorithms/a3c.py` ✅
- [x] **Discrete PPO** — `rl_algorithms/discrete_ppo.py` ✅
- [x] **Discrete SAC** — `rl_algorithms/discrete_sac.py` ✅

### continuous

- [x] **SAC v2** — `rl_algorithms/sac.py` ✅
- [x] **SAC v1** (旧版) — `rl_algorithms/sac_v1.py` ✅
- [x] **PPO** — `rl_algorithms/ppo.py` ✅
- [x] **DDPG** — `rl_algorithms/ddpg.py` ✅
- [x] **TD3** — `rl_algorithms/td3.py` ✅
- [x] **TQC** — `rl_algorithms/tqc.py` ✅
- [x] **GAIL** — `rl_algorithms/gail.py` ✅
- [x] **HER** — `rl_algorithms/her.py` ✅

---

## 📊 统计

| 状态 | 数量 |
|------|------|
| ✅ 已完成 | 23 |
| ⬜ 待实现 | 0 |
| 🔄 进行中 | 0 |
| ❌ 有 bug | 0 |
| **总计** | **23** |

## 📋 已注册的算法 (22 个)
```
dqn, double_dqn, dueling_dqn, c51, naf,
reinforce, reinforce_baseline, reinforce_continuous, reparam_pg, acktr,
a2c, a3c, discrete_ppo, discrete_sac,
ppo, sac, sac_v1, ddpg, td3, tqc, gail, her
```
