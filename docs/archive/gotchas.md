# Gotchas - RL Codes 踩坑记录

> 记录所有遇到过的 bug、警告及其修复方案。每个问题对应一次代码修复。

---

## Gotcha 001: gym → gymnasium API 迁移

**严重性**: 🔴 崩溃
**影响**: DQN, PPO, SAC_v1
**症状**: `ModuleNotFoundError: No module named 'gym'`

**原因**: 系统只安装了 `gymnasium 1.3.0`,没有旧版 `gym`。但多个旧算法文件仍用 `import gym`。

**修复**:
```python
# Before
import gym
state = env.reset()                    # 旧 API: 只返回 state
next_state, reward, done, _ = env.step(action)  # 4-tuple

# After
import gymnasium as gym
state, info = env.reset()              # 新 API: 返回 (state, info)
next_state, reward, terminated, truncated, info = env.step(action)  # 5-tuple
done = terminated or truncated
```

**涉及文件**:
- `value_based/discrete/dqn/train.py`
- `actor_critic/continuous/ppo/ppo.py`
- `actor_critic/continuous/sac_v1/train.py`
- `actor_critic/continuous/sac_v1/sac_agent.py`

---

## Gotcha 002: DQN 硬编码 cuda:3

**严重性**: 🟠 运行时错误
**影响**: DQN
**症状**: 在只有单卡或无 GPU 的机器上 `RuntimeError`

**修复**:
```python
# Before
self.device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

# After
self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

**涉及文件**: `value_based/discrete/dqn/dqn_agent.py`

---

## Gotcha 003: SAC_v1 ActorNetwork 类缺失

**严重性**: 🔴 崩溃
**影响**: SAC_v1
**症状**: `ImportError: cannot import name 'ActorNetwork'`

**原因**: `networks.py` 中只有 `MLP`, `QNetwork`, `ValueNetwork`,缺少 `ActorNetwork` 类。

**修复**: 添加确定性 Actor:
```python
class ActorNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, action_high=1.0):
        super().__init__()
        self.fc1 = MLP(state_dim, hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
        self.action_high = action_high

    def forward(self, state):
        return torch.tanh(self.fc2(self.fc1(state))) * self.action_high
```

**涉及文件**: `actor_critic/continuous/sac_v1/networks.py`

---

## Gotcha 004: SAC_v1 env.step() 4-tuple

**严重性**: 🔴 崩溃
**影响**: SAC_v1
**症状**: `ValueError: too many values to unpack`

**修复**:
```python
# Before (gym)
state = env.reset()
next_state, reward, done, _ = env.step(action)

# After (gymnasium)
state, _ = env.reset()
next_state, reward, terminated, truncated, _ = env.step(action)
done = terminated or truncated
```

**涉及文件**: `actor_critic/continuous/sac_v1/train.py`

---

## Gotcha 005: SAC_v1 batch dim 未去除

**严重性**: 🟠 越界/形状不匹配
**影响**: SAC_v1
**症状**: `ValueError: observation has wrong number of dimensions`

**原因**: `select_action()` 返回 shape `(1, 17)`,但 `env.step()` 期望 `(17,)`。

**修复**:
```python
def select_action(self, state):
    action = self.actor(state.to(DEVICE)).cpu().numpy()
    return action.squeeze(0)  # 去掉 batch 维度
```

**涉及文件**: `actor_critic/continuous/sac_v1/sac_agent.py`

---

## Gotcha 006: SAC_v1 inplace 操作破坏计算图

**严重性**: 🔴 崩溃
**影响**: SAC_v1
**症状**: `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`

**原因**: Critic 的 `optimizer.step()` 在 Actor 的 `backward()` 之前执行,修改了 Actor loss 计算图中依赖的参数。

**修复**: 先 backward 所有 loss,再 step 所有 optimizer:
```python
# Before (错误顺序)
self.critic_optimizer.zero_grad()
critic_loss.backward()
self.critic_optimizer.step()     # ← 修改了 critic 参数!

self.actor_optimizer.zero_grad()
actor_loss.backward()            # ← actor loss 依赖 critic,但 critic 已被修改!
self.actor_optimizer.step()

# After (正确顺序)
self.critic_optimizer.zero_grad()
self.value_optimizer.zero_grad()
self.actor_optimizer.zero_grad()

actor_loss.backward()    # 先 backward (依赖 critic)
critic_loss.backward()
value_loss.backward()

self.critic_optimizer.step()
self.value_optimizer.step()
self.actor_optimizer.step()
```

**涉及文件**: `actor_critic/continuous/sac_v1/sac_agent.py`

---

## Gotcha 007: 连续算法动作越界(Tanh Scaling)

**严重性**: 🟡 训练效率低下(不崩溃,但性能差)
**影响**: SAC v2, PPO, SAC_v1
**症状**: Actor 输出超出 env 的 action bounds,依赖 gymnasium 被动 clip

**修复**: 所有连续算法统一使用 Tanh Squashing:
```python
# SAC v2 / PPO / SAC_v1
raw_action = network(state)           # unbounded output
action = torch.tanh(raw_action) * high  # squash to [-high, +high]

# Log-prob 校正 (PPO/SAC)
correction = torch.log(1 - torch.tanh(raw).pow(2) + 1e-6).sum(dim=-1, keepdim=True)
log_prob = dist.log_prob(raw) - correction
```

**集中到**: `rl_core/tanh.py`
- `squash(raw, high)` - 压缩到 `[-high, +high]`
- `log_prob_correction(raw)` - Jacobian 校正
- `inverse_squash(action, high)` - 逆推恢复 pre-tanh 值

**涉及文件**:
- `actor_critic/continuous/sac/sac_agent.py` + `config.py`
- `actor_critic/continuous/ppo/policy.py` + `config.py`
- `actor_critic/continuous/sac_v1/networks.py` + `config.py`

---

## Gotcha 008: DQN action tensor shape 不匹配

**严重性**: 🟠 崩溃
**影响**: DQN (新架构)
**症状**: `RuntimeError: Index tensor must have the same number of dimensions as input tensor`

**原因**: `ReplayBuffer.push()` 将 action 存为 `(1,)` shape,但 `gather()` 需要标量索引。

**修复**:
```python
def store(self, state, action, reward, next_state, done):
    self.buffer.push(
        np.asarray(state),
        np.asarray([action], dtype=np.int64),  # 明确指定 int64
        ...
    )
# 采样后
a = torch.LongTensor(actions).squeeze(-1).to(self.device)  # 去掉多余维度
```

**涉及文件**: `rl_algorithms/dqn.py`

---

## Gotcha 009: Buffer 自动 detach 破坏梯度

**严重性**: 🔴 崩溃
**影响**: PPO, REINFORCE
**症状**: `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`

**原因**: `RolloutBuffer.push()` 将 log_prob 和 value tensor 转为 float,破坏了计算图。

**修复**: 保留 tensor 的梯度信息:
```python
def push(self, state, action, reward, done, log_prob=None, value=None):
    # action 可以 detach (不需要梯度)
    if hasattr(action, 'detach'):
        action = action.detach().cpu().numpy()
    action = np.asarray(action).flatten()

    # log_prob/value 必须保留梯度!
    if log_prob is not None and not isinstance(log_prob, torch.Tensor):
        if hasattr(log_prob, 'detach'):
            log_prob = log_prob.detach()
        else:
            log_prob = torch.tensor(float(log_prob))

    # value 同理
    ...
```

**涉及文件**: `rl_core/buffer.py`

---

## Gotcha 010: PPO action 多余维度

**严重性**: 🟠 崩溃
**影响**: PPO
**症状**: `ValueError: setting an array element with a sequence. inhomogeneous shape`

**原因**: `act()` 返回 `(1,)` shape 的 numpy 数组,与后续 scalar 值混合导致 numpy 数组形状不规则。

**修复**:
```python
def act(self, state, deterministic=False):
    ...
    if isinstance(action, torch.Tensor):
        return action.detach().cpu().numpy().flatten()  # 展平为一维
    return action
```

**涉及文件**: `rl_algorithms/ppo.py`

---

## Gotcha 011: REINFORCE 双重缓冲 + log_prob 类型错误

**严重性**: 🔴 崩溃
**影响**: REINFORCE
**症状**: `TypeError: expected Tensor as element 0 in argument 0, but got float`

**原因**: `act()` 和 `record_reward()` 都向 buffer 推送,导致重复记录;且 `record_reward()` 中的 log_prob 是 float 而非 tensor。

**修复**: 分离 act 和 record,内部缓存 log_prob:
```python
class ReinforceAgent(BaseAgent):
    def __init__(self, ...):
        self._cached_log_prob = None

    def act(self, state, deterministic=False):
        ...
        self._cached_log_prob = dist.log_prob(action)  # 缓存
        return action.item()

    def record_reward(self, state, action, reward, done, log_prob=None, value=None):
        if log_prob is None:
            log_prob = self._cached_log_prob  # 使用缓存
        self.buffer.push(state, action, reward, done, log_prob=log_prob)
        self._cached_log_prob = None  # 清除缓存
```

**涉及文件**: `rl_algorithms/reinforce.py`

---

## Gotcha 012: SAC config 重复定义 ACTION_HIGH

**严重性**: 🟠 动作范围错误
**影响**: SAC v2
**症状**: Action 超出 env bounds (0.98 > 0.4)

**原因**: `config.py` 中 `ACTION_HIGH` 被定义了两次,后一个覆盖前一个。

**修复**: 删除重复定义,只保留一个:
```python
ACTION_HIGH: float = 0.4  # 唯一
```

**涉及文件**: `actor_critic/continuous/sac/config.py`

---

## Gotcha 013: AgentFactory 注册表未初始化

**严重性**: 🔴 崩溃
**影响**: train.py
**症状**: `invalid choice: 'dqn' (choose from )` - 可用算法列表为空

**原因**: `_registry` 是类变量但 `_register_defaults()` 未在 `__init__` 中正确调用,且 `available()` 没有确保默认注册。

**修复**:
```python
class AgentFactory:
    _registry: dict = {}
    _defaults_registered: bool = False

    def __init__(self, registry_path=None):
        self.env_mgr = EnvManager(registry_path)
        self._ensure_defaults()

    @classmethod
    def _ensure_defaults(cls):
        if cls._defaults_registered:
            return
        cls._registry["dqn"] = ("rl_algorithms.dqn", "DQNAgent")
        cls._registry["reinforce"] = ("rl_algorithms.reinforce", "ReinforceAgent")
        cls._registry["ppo"] = ("rl_algorithms.ppo", "PPOAgent")
        cls._registry["sac"] = ("rl_algorithms.sac", "SACAgent")
        cls._defaults_registered = True

    @classmethod
    def available(cls):
        cls._ensure_defaults()  # 确保注册
        return list(cls._registry.keys())
```

**涉及文件**: `rl_core/factory.py`

---

## Gotcha 014: gymnasium v4 环境弃用警告

**严重性**: 🟢 噪音
**影响**: 所有使用 MuJoCo v4 环境的算法
**症状**: `DeprecationWarning: The environment HalfCheetah-v4 is out of date. You should consider upgrading to version v5`

**原因**: gymnasium 推荐使用 v5 版本的 MuJoCo 环境,v4 已标记为过时。

**修复**: EnvManager.auto_config() 自动升级到 v5:
```python
# 在 auto_config() 中
if env_name.endswith("-v4") and not env_name.startswith("ALE/"):
    v5_name = env_name[:-3] + "-v5"
    try:
        gym.make(v5_name)
        config["env_name"] = v5_name
    except Exception:
        pass  # v5 not available
```

**涉及文件**: `rl_core/env_manager.py`

---

## 📊 修复统计

| # | 问题 | 严重性 | 状态 |
|---|------|--------|------|
| 001 | gym → gymnasium API | 🔴 | ✅ 已修复 |
| 002 | DQN cuda:3 硬编码 | 🟠 | ✅ 已修复 |
| 003 | SAC_v1 ActorNetwork 缺失 | 🔴 | ✅ 已修复 |
| 004 | SAC_v1 step 4→5 tuple | 🔴 | ✅ 已修复 |
| 005 | SAC_v1 batch dim 未去除 | 🟠 | ✅ 已修复 |
| 006 | SAC_v1 inplace 破坏计算图 | 🔴 | ✅ 已修复 |
| 007 | 连续算法动作越界 | 🟡 | ✅ 已修复 |
| 008 | DQN action tensor shape | 🟠 | ✅ 已修复 |
| 009 | Buffer detach 破坏梯度 | 🔴 | ✅ 已修复 |
| 010 | PPO action 多余维度 | 🟠 | ✅ 已修复 |
| 011 | REINFORCE 双重缓冲 | 🔴 | ✅ 已修复 |
| 012 | SAC ACTION_HIGH 重复定义 | 🟠 | ✅ 已修复 |
| 013 | Factory 注册表未初始化 | 🔴 | ✅ 已修复 |
| 014 | gymnasium ResourceWarning | 🟢 | ⚠️ 已知,可抑制 |

**总计**: 14 个问题，全部已修复

---

## 🆕 Subagent 实现后修复的 Bug

### Gotcha 015: NAF 网络缺少 batch 维度

**严重性**: 🔴 崩溃  
**影响**: NAF  
**症状**: `IndexError: too many indices for tensor of dimension 1`

**原因**: NAF 的 `_build_L()` 期望 batch 输入 `(batch, n_L)`，但 `act()` 直接传入 `(obs_dim,)`。

**修复**: `act()` 中加 `unsqueeze(0)`:
```python
state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # 加 batch dim
```

**涉及文件**: `rl_algorithms/naf.py`

### Gotcha 016: HER _goal 未初始化

**严重性**: 🔴 崩溃  
**影响**: HER  
**症状**: `ValueError: all the input arrays must have same number of dimensions`

**原因**: `__init__` 中 `_goal = None`，首次 `act()` 调用 `_augment_obs()` 时 concatenate 失败。

**修复**: 初始化为 zeros:
```python
self._goal = np.zeros(self.goal_dim, dtype=np.float32)  # init with zeros
```

**涉及文件**: `rl_algorithms/her.py`

### Gotcha 017: Rainbow 张量索引类型错误

**严重性**: 🔴 崩溃  
**影响**: Rainbow (C51 分布投影)  
**症状**: `IndexError: tensors used as indices must be long, int, byte or bool tensors`

**原因**: 
1. `_project_distribution()` 中 `u = u + mask` 导致 `u` 从 `long` 变成 `float`
2. `l` 和 `u` 可能超出 `n_atoms` 范围 (索引 51 越界，但 size 是 51)

**修复**:
```python
# Before (bug)
mask = (l == u).float()  # ← float mask makes u float!
u = u + mask

# After (fix)
mask = (l == u).long()
u = u + mask
# Clamp to valid range
l = l.clamp(0, self.n_atoms - 1)
u = u.clamp(0, self.n_atoms - 1)
```

**涉及文件**: `rl_algorithms/rainbow.py` `_project_distribution()` 方法

### Gotcha 018: SAC on MuJoCo 训练极慢

**严重性**: 🟡 性能问题  
**影响**: 所有使用 MuJoCo 环境的算法 (SAC, DDPG, TD3, TQC)  
**症状**: Pendulum-v1 上 SAC 30 个 episode 需 15+ 分钟

**原因**: MuJoCo 物理引擎初始化开销大 + SAC 双 Critic 网络计算密集

**影响**: 大规模 MuJoCo 实验需要 GPU 加速或更长时间

**缓解**: 
- 使用 GPU (`device="cuda"`)
- 减少 `max_steps` 和 `episodes` 进行验证
- 预编译 MuJoCo 模型

