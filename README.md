# RL Codes — 23 Reinforcement Learning Algorithms in PyTorch

[![PyPI](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.3.0-green)](https://gymnasium.farama.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue)](Dockerfile)

A comprehensive, factory-pattern collection of **23 reinforcement learning algorithms** implemented in PyTorch, with unified interfaces, configurable environments, and production-ready tooling.

---

## 📋 Algorithm Matrix

| Strategy ↓ / Action → | **Discrete** | **Continuous** |
|----------------------|-------------|---------------|
| **Value-Based**<br><small>Only Q/V, implicit policy</small> | DQN · Double DQN · Dueling DQN · C51 · Rainbow | NAF |
| **Policy Gradient**<br><small>Only π, no critic</small> | REINFORCE · REINFORCE+Baseline · ACKTR | REINFORCE-C · Reparam PG |
| **Actor-Critic**<br><small>π + V/Q jointly</small> | A2C · A3C · Discrete PPO · Discrete SAC | SAC · SAC-v1 · PPO · DDPG · TD3 · TQC · GAIL · HER |

**All 23 algorithms verified ✅** — each runs on its target environment with zero errors.

---

## 🚀 Quick Start

### Option 1: Direct (30 seconds)

```bash
# Install
pip install -r requirements.txt

# Train (one line)
python train.py --algo ppo --env Pendulum-v1 --episodes 200
```

### Option 2: Docker

```bash
docker build -t rl-codes --target cpu .
docker run -v $(pwd)/models:/app/models rl-codes python train.py --algo sac --env Pendulum-v1 --episodes 100
```

### Option 3: Make

```bash
make train ALGO=td3 ENV=HalfCheetah-v4 EPISODES=500
make verify    # smoke-test all 23 algorithms
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    train.py (entry point)                │
├─────────────────────────────────────────────────────────┤
│                  AgentFactory.create()                   │
│         name + env_name → auto-configured agent          │
├─────────────┬──────────────┬──────────────┬─────────────┤
│ rl_algorithms/           rl_core/        │  configs/   │
│ ┌─────┐┌───┐┌───┐┌────┐  ┌──────────┐   │ env_registry│
│ │DQN  ││SAC││PPO││Rain│  │BaseAgent │   │  .json      │
│ │     ││   ││   ││bow │  ├──────────┤   │  (126 envs) │
│ └─────┘└───┘└───┘└────┘  │Factory   │   └─────────────┘
│  ...18 more...           ├──────────┤
│                          │EnvManager│
└──────────────────────────├──────────┤
    docs/                  │Buffer    │
    ARCHITECTURE.md        ├──────────┤
    gotchas.md             │Networks  │
    algorithms.md          ├──────────┤
    environments.md        │TanhSquash│
                           └──────────┘
```

**Design Principles:**

| Principle | Implementation |
|-----------|---------------|
| **Factory Pattern** | `AgentFactory.create(name, env_name)` — one line, any algorithm |
| **Open/Closed** | New algorithms: implement `BaseAgent` + register (no changes to training loop) |
| **Environment-Agnostic** | `env_registry.json` drives auto-config; supports 126 Gymnasium envs |
| **Shared Utilities** | `rl_core/` provides Buffer, Networks, Tanh squashing for all algorithms |

---

## 📁 Project Structure

```
rl-codes/
├── rl_core/                  # Core framework (7 modules)
│   ├── agent.py              # BaseAgent abstract class
│   ├── factory.py            # AgentFactory — dynamic algorithm loading
│   ├── env_manager.py        # EnvManager — registry-driven config
│   ├── buffer.py             # ReplayBuffer + RolloutBuffer
│   ├── networks.py           # MLP, CNN, ActorCriticNet
│   └── tanh.py               # Tanh squashing for continuous actions
│
├── rl_algorithms/            # 23 algorithm implementations
│   ├── dqn.py                # Deep Q-Network
│   ├── double_dqn.py         # Double DQN
│   ├── dueling_dqn.py        # Dueling DQN
│   ├── c51.py                # Categorical DQN
│   ├── rainbow.py            # Rainbow (6-in-1 DQN)
│   ├── naf.py                # Normalized Advantage Function
│   ├── reinforce.py          # REINFORCE (MC Policy Gradient)
│   ├── reinforce_baseline.py # REINFORCE + V(s) Baseline
│   ├── reinforce_continuous.py
│   ├── reparam_pg.py         # Reparameterization Policy Gradient
│   ├── acktr.py              # Kronecker-factored Trust Region
│   ├── a2c.py                # Advantage Actor-Critic
│   ├── a3c.py                # Asynchronous A2C (single-process)
│   ├── discrete_ppo.py       # PPO for discrete actions
│   ├── discrete_sac.py       # SAC for discrete actions
│   ├── ppo.py                # Proximal Policy Optimization
│   ├── sac.py                # Soft Actor-Critic
│   ├── sac_v1.py             # SAC with separate Value network
│   ├── ddpg.py               # Deep Deterministic Policy Gradient
│   ├── td3.py                # Twin Delayed DDPG
│   ├── tqc.py                # Truncated Quantile Critics
│   ├── gail.py               # Generative Adversarial Imitation
│   └── her.py                # Hindsight Experience Replay
│
├── train.py                  # Unified training script
├── configs/env_registry.json # 126 environments metadata
├── docs/                     # Documentation
│   ├── ARCHITECTURE.md       # Architecture deep-dive
│   ├── algorithms.md         # Algorithm taxonomy
│   ├── environments.md       # Environment classification
│   ├── compatibility.md      # API compatibility report
│   └── gotchas.md            # 16 bugs & fixes documented
│
├── Dockerfile                # CPU + GPU multi-stage
├── docker-compose.yml        # cpu / gpu / dev services
├── Makefile                  # train, verify, clean, docker
├── pyproject.toml            # pip install support
└── requirements.txt          # Dependencies
```

---

## 📂 Code Category Map

### `rl_core/` — Core Framework (7 files, 1,105 lines)

| Module | Purpose |
|--------|---------|
| `agent.py` | `BaseAgent` abstract class — unified interface for all 23 algorithms |
| `factory.py` | `AgentFactory` — dynamic algorithm loading & registration |
| `env_manager.py` | `EnvManager` — registry-driven environment configuration |
| `buffer.py` | `ReplayBuffer` (off-policy) + `RolloutBuffer` (on-policy) with GAE |
| `networks.py` | `MLP`, `CNN`, `ActorCriticNet` — shared network architectures |
| `tanh.py` | Tanh squashing utilities for continuous action spaces |

### `rl_algorithms/` — 23 Algorithm Implementations (24 files, 4,398 lines)

| Category | Algorithm | File | Lines | Env |
|----------|-----------|------|-------|-----|
| **Value-Based** | DQN | `dqn.py` | 115 | CartPole-v1 |
| (Discrete) | Double DQN | `double_dqn.py` | 119 | CartPole-v1 |
| | Dueling DQN | `dueling_dqn.py` | 153 | CartPole-v1 |
| | C51 | `c51.py` | 198 | CartPole-v1 |
| | Rainbow | `rainbow.py` | 422 | CartPole-v1 |
| **Value-Based** | NAF | `naf.py` | 220 | Pendulum-v1 |
| (Continuous) | | | | |
| **Policy Gradient** | REINFORCE | `reinforce.py` | 152 | CartPole-v1 |
| (Discrete) | REINFORCE+Baseline | `reinforce_baseline.py` | 168 | CartPole-v1 |
| | ACKTR | `acktr.py` | 230 | CartPole-v1 |
| **Policy Gradient** | REINFORCE Continuous | `reinforce_continuous.py` | 135 | Pendulum-v1 |
| (Continuous) | Reparam PG | `reparam_pg.py` | 135 | Pendulum-v1 |
| **Actor-Critic** | A2C | `a2c.py` | 152 | CartPole-v1 |
| (Discrete) | A3C | `a3c.py` | 185 | CartPole-v1 |
| | Discrete PPO | `discrete_ppo.py` | 168 | CartPole-v1 |
| | Discrete SAC | `discrete_sac.py` | 202 | CartPole-v1 |
| **Actor-Critic** | PPO | `ppo.py` | 172 | Pendulum-v1 |
| (Continuous) | SAC | `sac.py` | 167 | Pendulum-v1 |
| | SAC-v1 | `sac_v1.py` | 203 | Pendulum-v1 |
| | DDPG | `ddpg.py` | 167 | Pendulum-v1 |
| | TD3 | `td3.py` | 173 | Pendulum-v1 |
| | TQC | `tqc.py` | 189 | Pendulum-v1 |
| | GAIL | `gail.py` | 249 | Pendulum-v1 |
| | HER | `her.py` | 323 | Pendulum-v1 |

### `papers/` — Research Papers & Flowcharts (23 PDFs + 23 Flowcharts)

| Category | Papers | Flowcharts | Content |
|----------|--------|------------|---------|
| Value-Based Discrete | 5 PDFs | 5 `.md` | DQN → Rainbow |
| Value-Based Continuous | 1 PDF | 1 `.md` | NAF |
| Policy Gradient Discrete | 3 PDFs | 3 `.md` | REINFORCE → ACKTR |
| Policy Gradient Continuous | 2 PDFs | 2 `.md` | REINFORCE-C → Reparam PG |
| Actor-Critic Discrete | 4 PDFs | 4 `.md` | A2C → Discrete SAC |
| Actor-Critic Continuous | 8 PDFs | 8 `.md` | PPO → HER |

### `docs/` — Documentation (5 files, 1,201 lines)

| File | Lines | Content |
|------|-------|---------|
| `ARCHITECTURE.md` | 269 | Architecture deep-dive with diagrams |
| `algorithms.md` | 149 | Algorithm taxonomy & evolution roadmap |
| `environments.md` | 183 | Environment classification (discrete vs continuous) |
| `compatibility.md` | 174 | API compatibility report & fix records |
| `gotchas.md` | 426 | 16 bugs, fixes & root cause analysis |

### Root Configuration Files

| File | Size | Purpose |
|------|------|---------|
| `README.md` | 11.7 KB | Project overview & quick start |
| `Dockerfile` | 2.1 KB | CPU + GPU multi-stage build |
| `docker-compose.yml` | 1.2 KB | cpu / gpu / dev services |
| `Makefile` | 3.5 KB | train, verify, clean, docker targets |
| `requirements.txt` | 709 B | Python dependencies |
| `pyproject.toml` | 1.0 KB | pip install support |
| `train.py` | 4.8 KB | Unified training script |
| `.env.example` | 712 B | Environment variable template |
| `.gitignore` | 721 B | Git ignore rules |
| `TODO.md` | 2.1 KB | Implementation checklist |
| `configs/env_registry.json` | ~50 KB | 126 environments metadata |

### Grand Totals

| Metric | Count |
|--------|-------|
| Python files | 81 |
| Markdown files | 63 |
| PDF papers | 23 |
| Mermaid flowcharts | 23 |
| Total Python lines | ~7,900 |
| Total size | 59 MB |

---

## 📖 Algorithm Deep-Dive

Each algorithm is documented in its directory `value_based/discrete/XXX/`, `policy_gradient/.../`, or `actor_critic/.../` with:

- `README.md` — Core idea, formulas, recommended environments, references
- `config.py` — Default hyperparameters
- `train.py` — Standalone training script

### Reading Order (Beginner → Advanced)

| Level | Algorithms | Concept |
|-------|-----------|---------|
| **入门** | DQN → REINFORCE | Q-learning vs Policy Gradient |
| **进阶** | Double DQN → REINFORCE+Baseline → A2C | Bias-variance tradeoff |
| **高级** | PPO → SAC → TD3 | State-of-the-art continuous control |
| **前沿** | Rainbow → TQC → GAIL → HER | Distributional RL, Imitation, HER |

---

## 🧪 Environment Support

| Category | Environments | Discrete | Continuous |
|----------|-------------|----------|------------|
| Classic Control | CartPole, MountainCar, Acrobot, Pendulum | ✅ | ✅ |
| Box2D | LunarLander, BipedalWalker, CarRacing | ✅ | ✅ |
| MuJoCo | HalfCheetah, Hopper, Walker2d, Ant, Humanoid, ... | — | ✅ (12 envs) |
| Atari | 104 ALE games (Breakout, Pong, SpaceInvaders, ...) | ✅ (104) | — |

Full details: [`docs/environments.md`](docs/environments.md)

---

## 🔧 Configuration

### CLI Options

```
python train.py --algo ALGO --env ENV [OPTIONS]

Required:
  --algo        Algorithm name (see Algorithm Matrix)
  --env         Gymnasium environment name

Options:
  --episodes    Training episodes (default: 1000)
  --max-steps   Max steps per episode (default: 500)
  --lr          Override learning rate
  --hidden      Override hidden layer sizes (e.g. --hidden 256 256)
  --render      Render environment (requires display)
  --log-dir     Log directory (default: ./logs)
  --save-dir    Model save directory (default: ./models)
  --log-interval Print stats every N episodes (default: 10)
```

### 📊 Logging & Monitoring

Every training run automatically produces:

| Output | Location | Content |
|--------|----------|---------|
| **Console** | stdout | Episode reward, moving average, best, loss |
| **File log** | `logs/{algo}/{env}/train.log` | Timestamped loguru logs with rotation |
| **CSV** | `logs/{algo}/{env}/metrics.csv` | Structured data for pandas analysis |
| **TensorBoard** | `logs/{algo}/{env}/tensorboard/` | Accumulated reward, loss, best, step rate |
| **Checkpoints** | `models/{algo}_best.pth` | Best model saved automatically |

```bash
# View TensorBoard dashboard
tensorboard --logdir logs/

# Analyze CSV data with pandas
python -c "
import pandas as pd
df = pd.read_csv('logs/ppo/Pendulum-v1/metrics.csv')
print(df.describe())
df.plot(x='episode', y='reward'); plt.savefig('training.png')
```

### Programmatic API

```python
from rl_core.factory import AgentFactory

factory = AgentFactory()

# Create any algorithm with auto-config
agent = factory.create("ppo", "HalfCheetah-v4")

# Override hyperparameters
agent = factory.create("sac", "Humanoid-v5", learning_rate=1e-3, alpha=0.1)

# Register custom algorithms
AgentFactory.register("my_algo", "my_module", "MyAlgoAgent")
```

---

## 🐳 Docker

### CPU

```bash
docker build --target cpu -t rl-codes:cpu .
docker run -v $(pwd)/models:/app/models rl-codes:cpu \
    python train.py --algo ppo --env Pendulum-v1 --episodes 100
```

### GPU + MuJoCo

```bash
docker build --target gpu -t rl-codes:gpu .
docker run --gpus all -v $(pwd)/models:/app/models rl-codes:gpu \
    python train.py --algo sac --env HalfCheetah-v4 --episodes 500
```

### Development

```bash
docker compose up rl-dev
# Inside container: interactive shell with full project access
```

---

## 📊 Performance Notes

| Algorithm | Env | Typical Episodes to Converge | Notes |
|-----------|-----|-----------------------------|-------|
| DQN | CartPole-v1 | 100-200 | Fast, stable |
| Rainbow | CartPole-v1 | 50-100 | Best sample efficiency |
| PPO | Pendulum-v1 | 100-300 | On-policy, needs more env steps |
| SAC | HalfCheetah-v4 | 200-500 | Off-policy, sample efficient |
| TD3 | HalfCheetah-v4 | 150-400 | Deterministic, fast inference |

> ⚠️ **REINFORCE**: Pure policy gradient exhibits high variance and may not stably converge on CartPole. Use REINFORCE+Baseline for variance reduction.

---

## 🤝 Contributing

### Adding a New Algorithm

1. Create `rl_algorithms/my_algo.py` — inherit from `BaseAgent`:
```python
from rl_core.agent import BaseAgent

class MyAlgoAgent(BaseAgent):
    def __init__(self, obs_shape, act_shape, act_type, config): ...
    def act(self, state, deterministic=False): ...
    def update(self, **kwargs): ...
    def save(self, path): ...
    def load(self, path): ...
```

2. Register in [`rl_core/factory.py`](rl_core/factory.py):
```python
cls._registry["my_algo"] = ("rl_algorithms.my_algo", "MyAlgoAgent")
```

3. Add docs: `docs/`, `configs/env_registry.json`

4. Verify: `make verify`

---

## 📚 References

- Sutton & Barto, *Reinforcement Learning: An Introduction* (2018)
- [Spinning Up in Deep RL](https://spinningup.openai.com/) — OpenAI
- [Deep RL Hands-On](https://github.com/PacktPublishing/Deep-Reinforcement-Learning-Hands-On) — Maxim Lapan
- [EasyRL](https://github.com/datawhalechina/easy-rl) — 李宏毅 RL 课程
- [RL-Adventure-2](https://github.com/princewen/tensorflow_practice/tree/master/RL-Adventure-2)
- [Mava](https://github.com/instadeepai/Mava) — Multi-Agent RL

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
