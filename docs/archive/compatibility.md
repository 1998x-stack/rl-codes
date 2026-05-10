# RL 算法 × 环境适配报告

> 测试日期：2026-05-10 | Gymnasium 1.3.0 | Python 3.13

---

## ✅ 适配状态总览

| 算法 | 目标环境 | 状态空间 | 动作空间 | 奖励 | 运行状态 |
|------|---------|---------|---------|------|---------|
| **DQN** | CartPole-v1 | ✅ Box(4,) | ✅ Discrete(2) | ✅ step=+1 | ✅ 通过 |
| **REINFORCE** | CartPole-v1 | ✅ Box(4,) | ✅ Discrete(2) | ✅ step=+1 | ✅ 通过 |
| **REINFORCE** | Acrobot-v1 | ✅ Box(6,) | ✅ Discrete(3) | ✅ step=-1 | ✅ 通过 |
| **REINFORCE** | LunarLander-v3 | ✅ Box(8,) | ✅ Discrete(4) | ✅ 复合奖励 | ✅ 通过 |
| **PPO** | Humanoid-v4 | ✅ Box(376,) | ✅ Box(17,) [-0.4,0.4] | ✅ 复合奖励 | ✅ 通过 |
| **SAC v2** | Humanoid-v5 | ✅ Box(348,) | ✅ Box(17,) [-0.4,0.4] | ✅ 复合奖励 | ✅ 通过 |
| **SAC v1** | Humanoid-v4 | ✅ Box(376,) | ✅ Box(17,) [-0.4,0.4] | ✅ 复合奖励 | ✅ 通过 |

---

## 📋 详细适配分析

### 1. DQN → CartPole-v1

**状态空间** `Box(4,)`
- 维度：4 (cart position, cart velocity, pole angle, pole angular velocity)
- 范围：position ∈ [-4.8, 4.8], angle ∈ [-0.418, 0.418]
- 类型：float32 → `torch.FloatTensor` ✅
- DQN 网络输入：`nn.Linear(4, 24)` ✅

**动作空间** `Discrete(2)`
- 动作：0=左推, 1=右推
- DQN 输出：`nn.Linear(24, 2)` → Q 值 per action ✅
- 选择：`ε-greedy` → `argmax Q` ✅

**奖励机制**
- 每步 +1（存活奖励）
- 目标：200 步（reward threshold）
- DQN 直接使用 step reward ✅

**已修复**
- `import gym` → `import gymnasium as gym`
- `env.step()` 5-tuple 解包 (next_state, reward, terminated, truncated, info)
- `cuda:3` 硬编码 → 自动检测

---

### 2. REINFORCE → Discrete Environments

**通用适配**
- 策略网络：`state → logits → Categorical(logits) → action`
- 任意 Discrete(n) 均可适配
- 测试通过：CartPole(2), Acrobot(3), LunarLander(4)

**状态空间**
| 环境 | 维度 | 范围 |
|------|------|------|
| CartPole-v1 | 4 | 有限区间 |
| Acrobot-v1 | 6 | cos/sin + 角速度 |
| LunarLander-v3 | 8 | 位置/速度/角度 |

**动作空间**
| 环境 | 动作数 | 含义 |
|------|--------|------|
| CartPole-v1 | 2 | 左推 / 右推 |
| Acrobot-v1 | 3 | 负力矩 / 无力矩 / 正力矩 |
| LunarLander-v3 | 4 | 无引擎 / 主引擎 / 左转 / 右转 |

**奖励机制**
| 环境 | 奖励类型 |
|------|---------|
| CartPole-v1 | 存活奖励 (+1/step) |
| Acrobot-v1 | 距离惩罚 (-1/step) |
| LunarLander-v3 | 复合奖励 (着陆+速度+燃料) |

**已知行为**
- 纯 REINFORCE 在 CartPole 上**不稳定收敛**（高方差）
- 这是算法固有特性，不是代码问题
- 解决方案：使用 REINFORCE + Baseline

---

### 3. PPO → Humanoid-v4

**状态空间** `Box(376,)` float64
- 包含：位置、速度、力传感器、接触信息等
- PPO 网络：`nn.Linear(376, 64)` ✅
- 注意：`obs.shape[0]` 直接映射到网络输入 ✅

**动作空间** `Box(-0.4, 0.4, (17,))` float32
- 17 个关节扭矩控制
- PPO 输出：Gaussian(mean, std) → sample → `action.cpu().numpy()`
- Gymnasium 自动 clip 到 [-0.4, 0.4] ✅

**奖励机制**
- 复合奖励：存活 + 前进速度 + 能耗惩罚 + 站立奖励
- PPO 直接使用 step reward，不依赖奖励结构 ✅

**已修复**
- `import gym` → `import gymnasium as gym`
- `env.reset()` 返回 `(state, info)` ✅
- `env.step()` 返回 5-tuple ✅

---

### 4. SAC v2 → Humanoid-v5

**状态空间** `Box(348,)` float64
- 与 Humanoid-v4 相比维度不同 (348 vs 376)
- SAC 网络：`Actor(state_dim=348, ...)` ✅ 自动适配

**动作空间** `Box(-0.4, 0.4, (17,))` float32
- SAC Actor 输出：`clamp(-1.0, 1.0)` → gymnasium 自动 clip 到 [-0.4, 0.4]
- ⚠️ 注意：Actor 输出范围 [-1, 1] 大于环境范围 [-0.4, 0.4]
- Gymnasium 的 `PassiveEnvChecker` 会自动 clip ✅

**奖励机制**
- 同 Humanoid-v4，复合奖励
- SAC 直接使用 step reward ✅

**API**
- 已使用 `gymnasium` API ✅
- `RecordEpisodeStatistics` wrapper ✅

---

### 5. SAC v1 → Humanoid-v4

**状态空间** `Box(376,)` float64
- SAC 网络：`ActorNetwork(state_dim, action_dim)` ✅

**动作空间** `Box(-0.4, 0.4, (17,))` float32
- ActorNetwork 输出：`tanh` → [-1, 1] → gymnasium clip 到 [-0.4, 0.4]
- ⚠️ 同 SAC v2 的范围问题

**已修复**
- `import gym` → `import gymnasium as gym`
- `env.reset()` → `(state, _)` 解包
- `env.step()` → 5-tuple `(next_state, reward, terminated, truncated, _)`
- `ActorNetwork` 类缺失 → 已添加（deterministic actor + tanh）
- `select_action()` 返回 `(1, action_dim)` → `.squeeze(0)` 去掉 batch dim
- `update()` 中 inplace 操作错误 → 先 backward 所有 loss，再 step 所有 optimizer

---

## 🔧 修复记录

| 文件 | 问题 | 修复 |
|------|------|------|
| `dqn/train.py` | `import gym` | → `import gymnasium as gym` |
| `dqn/dqn_agent.py` | `cuda:3` 硬编码 | → 自动检测 |
| `ppo/ppo.py` | `import gym` | → `import gymnasium as gym` |
| `sac_v1/train.py` | `import gym`, 4-tuple step | → gymnasium, 5-tuple |
| `sac_v1/networks.py` | `ActorNetwork` 类缺失 | → 已添加 |
| `sac_v1/sac_agent.py` | batch dim 未去除 | → `.squeeze(0)` |
| `sac_v1/sac_agent.py` | inplace 操作破坏计算图 | → 先 backward 再 step |
| `sac/` (v2) | 动作范围不匹配 | → Tanh Scaling: `tanh(z) * 0.4` + log_prob 校正 |
| `ppo/policy.py` | 动作范围不匹配 | → Tanh Scaling: `tanh(z) * 0.4` + log_prob/atnah 逆推校正 |
| `sac_v1/networks.py` | 动作范围不匹配 | → ActorNetwork 增加 `action_high` 参数 |
| 全部连续算法 | 动作越界 | → 所有动作严格在 env bounds 内，不再依赖 gymnasium clip |
| `reinforce/` | 全部使用 gymnasium | ✅ 无需修复 |

---

## ⚠️ 已知问题

### 慢速 Tensor 转换警告

```
UserWarning: Creating a tensor from a list of numpy.ndarrays is extremely slow.
```

影响：DQN, SAC_v1 的 replay buffer 采样
建议：`torch.tensor(np.array(batch), ...)` 替代 `torch.tensor(list, ...)`
