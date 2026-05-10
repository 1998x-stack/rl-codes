# RL Codes Architecture v2.0

> 基于 Factory Pattern 的可扩展强化学习框架

---

## 🏗️ 总体架构

```
rl-codes/
│
├── configs/
│   └── env_registry.json          ← 环境注册表 (state/action/reward info)
│
├── rl_core/                       ← 核心架构包
│   ├── __init__.py
│   ├── agent.py                   ← BaseAgent 抽象基类
│   ├── factory.py                 ← AgentFactory 工厂
│   ├── env_manager.py             ← EnvManager 环境管理器
│   ├── buffer.py                  ← ReplayBuffer / RolloutBuffer
│   ├── networks.py                ← MLP / CNN / ActorCriticNet
│   └── tanh.py                    ← Tanh squashing 工具
│
├── rl_algorithms/                 ← 算法实现包
│   ├── __init__.py
│   ├── dqn.py                     ← DQNAgent
│   ├── reinforce.py               ← ReinforceAgent
│   ├── ppo.py                     ← PPOAgent
│   └── sac.py                     ← SACAgent
│
├── train.py                       ← 统一训练脚本 (一行启动)
│
├── value_based/                   ← 旧实现 (保留)
├── policy_gradient/               ← 旧实现 (保留)
├── actor_critic/                  ← 旧实现 (保留)
│
└── docs/
    ├── algorithms.md              ← 算法分类体系
    ├── environments.md            ← 环境分类
    ├── compatibility.md           ← 适配报告
    └── ARCHITECTURE.md            ← 本文档
```

---

## 📐 设计模式

### 1. Factory Pattern — AgentFactory

```python
from rl_core.factory import AgentFactory

factory = AgentFactory()

# 一行创建任何算法+环境组合
agent = factory.create("dqn", "CartPole-v1")
agent = factory.create("ppo", "HalfCheetah-v4")
agent = factory.create("sac", "Humanoid-v5")

# 注册新算法
AgentFactory.register("td3", "rl_algorithms.td3", "TD3Agent")
```

### 2. Strategy Pattern — BaseAgent 接口

```python
class BaseAgent(ABC):
    @abstractmethod
    def act(self, state, deterministic=False) → action
    @abstractmethod
    def update(self, **kwargs) → loss_dict
    @abstractmethod
    def save(self, path) → None
    @abstractmethod
    def load(self, path) → None
```

所有算法实现统一接口，训练循环无需修改。

### 3. Registry Pattern — EnvManager

```json
{
  "categories": {
    "mujoco": {
      "HalfCheetah-v4": {
        "obs_type": "Box",
        "obs_shape": [17],
        "act_type": "Box",
        "act_dim": [6],
        "act_high": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "max_steps": 1000
      }
    }
  }
}
```

从 JSON 自动推导：
- 离散/连续 → 选择对应的策略网络
- action_high → Tanh scaling 参数
- obs_shape → 网络输入维度

---

## 🔄 数据流

```
User → train.py
         ↓
    AgentFactory.create(algo, env_name)
         ↓
    EnvManager.auto_config(env_name, algo)
         ↓ 加载 env_registry.json
         ↓ 合并算法默认参数
         ↓
    动态加载 rl_algorithms.{algo}.{Agent}
         ↓
    Agent(obs_shape, act_shape, act_type, config)
         ↓
    ┌─────────────────────────────────┐
    │         训练循环                  │
    │  state, _ = env.reset()          │
    │  action = agent.act(state)       │
    │  ns, r, t, tr = env.step(action) │
    │  agent.store/record(...)         │
    │  agent.update()                  │
    └─────────────────────────────────┘
```

---

## 📦 模块职责

### rl_core.agent.BaseAgent
- 定义统一接口 (act, update, save, load)
- 处理设备自动选择
- 提供算法名称属性

### rl_core.factory.AgentFactory
- 动态导入算法模块
- 从注册表自动配置环境参数
- 支持运行时注册新算法

### rl_core.env_manager.EnvManager
- 加载 env_registry.json
- 创建 gymnasium 环境 (支持 wrapper)
- 根据 env 属性生成算法配置

### rl_core.buffer
- **ReplayBuffer**: off-policy (DQN, SAC)
  - numpy 预分配数组，高效采样
- **RolloutBuffer**: on-policy (PPO, REINFORCE)
  - 支持 GAE 计算、mini-batch 迭代

### rl_core.networks
- **MLP**: 可配置隐藏层的多层感知机
- **CNN**: Atari 图像输入网络
- **ActorCriticNet**: 共享 backbone + 独立 head

### rl_core.tanh
- `squash()`: tanh 压缩到 env bounds
- `log_prob_correction()`: Jacobian 校正
- `inverse_squash()`: 逆推恢复 pre-tanh 值

---

## 🔌 扩展指南

### 添加新算法 (以 TD3 为例)

**Step 1:** 创建 `rl_algorithms/td3.py`

```python
from rl_core.agent import BaseAgent
from rl_core.networks import MLP
from rl_core.buffer import ReplayBuffer

class TD3Agent(BaseAgent):
    def __init__(self, obs_shape, act_shape, act_type, config):
        super().__init__(obs_shape, act_shape, act_type, config)
        # 构建 Actor + 双 Critic + 双 Target Critic
        ...

    def act(self, state, deterministic=False):
        # 返回动作
        ...

    def update(self, **kwargs):
        # 执行梯度更新，返回 loss dict
        ...

    def save(self, path): ...
    def load(self, path): ...
```

**Step 2:** 注册到工厂

```python
from rl_core.factory import AgentFactory
AgentFactory.register("td3", "rl_algorithms.td3", "TD3Agent")
```

**Step 3:** 使用

```bash
python train.py --algo td3 --env HalfCheetah-v4
```

### 添加新环境

在 `configs/env_registry.json` 中添加条目：

```json
{
  "categories": {
    "my_custom": {
      "MyEnv-v0": {
        "obs_type": "Box",
        "obs_shape": [10],
        "act_type": "Discrete",
        "act_n": 4,
        "max_steps": 500
      }
    }
  }
}
```

### 添加新默认超参数

在 `env_manager._algo_defaults()` 中添加：

```python
"td3": {
    "hidden_sizes": [256, 256],
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "policy_delay": 2,
    "action_noise": 0.2,
}
```

---

## ✅ 验证矩阵

| 算法 | 离散环境 | 连续环境 | Factory 创建 | 训练脚本 |
|------|---------|---------|-------------|---------|
| DQN | ✅ CartPole-v1 | ❌ | ✅ | ✅ |
| REINFORCE | ✅ CartPole-v1, Acrobot-v1 | ❌ | ✅ | ✅ |
| PPO | ✅ | ✅ Pendulum-v1 | ✅ | ✅ |
| SAC | ❌ | ✅ Pendulum-v1, HalfCheetah-v4 | ✅ | ✅ |

---

## 📊 对比：旧架构 vs 新架构

| 维度 | 旧架构 | 新架构 |
|------|--------|--------|
| 创建智能体 | 手动 import + 配置 | `factory.create(name, env)` |
| 环境信息 | 硬编码在代码中 | `env_registry.json` 集中管理 |
| 网络结构 | 每个算法独立定义 | `rl_core.networks` 复用 |
| 缓冲区 | 每个算法独立实现 | `rl_core.buffer` 统一 |
| Tanh Scaling | 散落在各算法中 | `rl_core.tanh` 集中 |
| 训练循环 | 每个算法一个脚本 | 统一 `train.py` |
| 添加新算法 | 需要修改多处 | 实现 BaseAgent + 注册 |
| 配置覆盖 | 修改 config.py | `--lr 1e-3` CLI 参数 |
