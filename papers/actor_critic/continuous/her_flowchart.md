# HER — Hindsight Experience Replay

> **Paper:** Andrychowicz et al. 2017, *"Hindsight Experience Replay"*
>
> **Key Insight:** Even failed attempts teach something. By **retroactively relabeling goals** with what was actually achieved, HER turns sparse-reward tasks into dense-learning problems — enabling RL to solve manipulation tasks with 100% sparse rewards.

## Core Idea

```
┌─────────────────────────────────────────────────────────┐
│  Original transition:                                   │
│    (s, a, g_desired, s') → reward = 0 (failed!)         │
│                                                         │
│  HER relabels with achieved goal:                       │
│    (s, a, g_achieved, s') → reward = ✓ (success!)       │
│    where g_achieved = f(s')                             │
│                                                         │
│  Multiple goals per transition:                         │
│    • Future strategy: sample random future s''          │
│      → g_her = f(s'')                                  │
│    • Also keep original desired goal                    │
│    → Each transition teaches MULTIPLE skills            │
└─────────────────────────────────────────────────────────┘
```

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor-Critic\n(e.g., DDPG/TD3/SAC)"]
        A2["Initialize Replay Buffer 𝒟"]
        A3["Define goal embedding:\ng → concatenate with state"]
        A4["Define achievement function:\ng_achieved = f(s)"]
    end

    subgraph EPISODE["🎲 Collect Episode"]
        B1["Sample desired goal:\ng ~ p(g)"]
        B2["Reset environment → s₀"]
        B3["For t = 0 to T:"]
        B4["Compute action:\na<sub>t</sub> = π(s<sub>t</sub>, g)"]
        B5["Execute a<sub>t</sub>, observe s<sub>t+1</sub>, r<sub>t</sub>"]
        B6["Store raw transition:\n(s<sub>t</sub>, a<sub>t</sub>, g, s<sub>t+1</sub>, r<sub>t</sub>)"]
        B7["Compute achieved goal:\ng<sub>t+1</sub> = f(s<sub>t+1</sub>)"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> B7
    end

    subgraph HER_RELABEL["🏷️ Hindsight Relabeling"]
        C1["For each transition in episode:\nExtract achieved goal g<sub>ach</sub> = f(s')"]
        C2["Future strategy:\nPick random future timestep t_future\n→ g<sub>HER</sub> = f(s<sub>t_future</sub>)"]
        C3["Create HER transitions:\n(s<sub>t</sub>, a<sub>t</sub>, g<sub>HER</sub>, s<sub>t+1</sub>, r<sub>HER</sub>)"]
        C4["Compute HER reward:\nr<sub>HER</sub> = I(‖s<sub>t+1</sub> − g<sub>HER</sub>‖ ≤ threshold)"]
        C5["Store both:\n• Original (g, r)\n• HER (g<sub>HER</sub>, r<sub>HER</sub>)"]
        C1 --> C2 --> C3 --> C4 --> C5
    end

    subgraph LEARN["📐 Base Algorithm Learning"]
        D1["Sample batch from 𝒟\n(mixed original + HER)"]
        D2["State input = concat(s, g)"]
        D3["Run base AC update:\n(e.g., DDPG, TD3, or SAC)"]
        D4["Critic: minimize TD error\nwith goal-conditioned Q(s, g, a)"]
        D5["Actor: maximize Q(s, g, μ(s, g))"]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    subgraph LOOP["🔁 Loop"]
        E1["Repeat episodes\nuntil success rate converges"]
    end

    INIT --> EPISODE
    EPISODE --> C1
    C5 --> D1
    D5 --> E1
    E1 -->|continue| B1

    style INIT fill:#e8f5e9
    style EPISODE fill:#e3f2fd
    style HER_RELABEL fill:#fff9c4
    style LEARN fill:#fff3e0
    style LOOP fill:#f3e5f5
```

## Goal-Conditioned Architecture

```
┌──────────────────────────────────┐
│         Input to Networks        │
│                                  │
│   State:   [x, y, z, ...]        │
│   Goal:    [gx, gy, gz, ...]      │
│   Action:  [ax, ay, az, ...]      │
│                                  │
│   Concatenate:                   │
│   Actor:   π([s; g]) → a          │
│   Critic:  Q([s; g], a)           │
└──────────────────────────────────┘
```

## HER Replay Strategies

| Strategy | How g<sub>HER</sub> is chosen | Effectiveness |
|---|---|---|
| **Future** (recommended) | Random future state in same episode | ✅ Best |
| Episode | Any state from same episode | Good |
| Final | Only final state of episode | OK |

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| HER ratio k | 4–8 | HER samples per real transition |
| Goal threshold | task-dependent | Success判定距离 |
| Replay strategy | Future | Goal selection method |
| Base algorithm | DDPG/TD3/SAC | Underlying AC method |
| Replay size | 10⁶ | Buffer capacity |
| Batch size | 256 | Minibatch size |

## Why HER Works

1. **Dense signal from sparse rewards** — every state reached becomes a "success" for some goal
2. **Automatic curriculum** — early episodes learn random sub-goals; later episodes chain them
3. **Universal value functions** — Q(s, g, a) generalizes across goals
