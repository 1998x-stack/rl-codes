# TD3 — Twin Delayed Deep Deterministic Policy Gradient

> **Paper:** Fujimoto et al. 2018, *"Addressing Function Approximation Error in Actor-Critic Methods"*
>
> **Key Insight:** DDPG catastrophically overestimates Q-values. TD3 fixes this with **three surgical changes**: twin critics (take min), delayed policy updates, and target policy smoothing noise.

## Three Core Improvements over DDPG

```
┌───────────────────────────────────────────────────────────┐
│  1️⃣  Twin Critics + Clipped Double Q-Learning             │
│      Q_target = r + γ · min(Q'₁, Q'₂)(s', a')             │
│      → Eliminates positive bias from single Q              │
│                                                           │
│  2️⃣  Delayed Policy Updates                               │
│      Update actor every d=2 critic updates                │
│      → Let Q converge before using it for policy gradient  │
│                                                           │
│  3️⃣  Target Policy Smoothing                              │
│      a' = μ'(s') + clip(ε, −c, c), ε ~ N(0, σ)            │
│      → Prevents exploiting Q-function errors              │
└───────────────────────────────────────────────────────────┘
```

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor μ<sub>θ</sub>(s)"]
        A2["Initialize Critic Q<sub>φ1</sub>(s, a)"]
        A3["Initialize Critic Q<sub>φ2</sub>(s, a)"]
        A4["Initialize Target Actor μ'<sub>θ</sub> ← μ<sub>θ</sub>"]
        A5["Initialize Target Q'<sub>φ̄1</sub> ← Q<sub>φ1</sub>"]
        A6["Initialize Target Q'<sub>φ̄2</sub> ← Q<sub>φ2</sub>"]
        A7["Empty Replay Buffer 𝒟"]
        A8["Initialize step counter t = 0"]
    end

    subgraph INTERACT["🎲 Environment Interaction"]
        B1["Observe state s"]
        B2["Compute deterministic action:\nμ<sub>θ</sub>(s)"]
        B3["Add exploration noise:\na = μ<sub>θ</sub>(s) + clip(ε, −c, c)\nε ~ N(0, σ<sub>explore</sub>)"]
        B4["Execute a, observe r, s'"]
        B5["Store (s, a, r, s') in 𝒟"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph Q_UPDATE["📐 Twin Critic Update (every step)"]
        C1["Sample batch from 𝒟"]
        C2["Compute smoothed target action:\na' = μ'<sub>θ</sub>(s') + clip(ε, −c, c)\nε ~ N(0, σ<sub>smooth</sub>)"]
        C3["Compute Q target (MIN of twins):\ny = r + γ · min<sub>i</sub> Q'<sub>φ̄i</sub>(s', a')"]
        C4["Update both critics:\nL<sub>Qφi</sub> = (Q<sub>φi</sub>(s,a) − y)², i∈{1,2}"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph DELAY_CHECK["⏱️ Delay Check"]
        D1["t mod policy_freq == 0?\n(policy_freq = 2)"]
    end

    subgraph ACTOR_UPDATE["🎭 Actor Update (delayed)"]
        E1["Compute deterministic policy gradient:\n∇<sub>θ</sub>J = E[∇<sub>a</sub>Q<sub>φ1</sub>(s,a) · ∇<sub>θ</sub>μ<sub>θ</sub>(s)]"]
        E2["Gradient ascent on θ\n(maximize Q<sub>φ1</sub>)"]
        E3["Update both target networks:\nμ' ← τμ + (1−τ)μ'\nQ' ← τQ + (1−τ)Q'"]
        E1 --> E2 --> E3
    end

    subgraph SKIP["⏭️ Skip Actor Update"]
        F1["t mod policy_freq ≠ 0\n→ Skip actor, update Q only"]
    end

    INIT --> INTERACT
    INTERACT --> C1
    C4 --> D1
    D1 -->|Yes (t%2==0)| E1
    D1 -->|No| F1
    E3 --> G1["t ← t + 1"]
    F1 --> G1
    G1 -->|continue| B1

    style INIT fill:#e8f5e9
    style INTERACT fill:#e3f2fd
    style Q_UPDATE fill:#fff3e0
    style DELAY_CHECK fill:#fff9c4
    style ACTOR_UPDATE fill:#fce4ec
    style SKIP fill:#f5f5f5
```

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| Policy delay d | 2 | Update actor every d critic steps |
| Smoothing noise σ | 0.2 | Target action noise std |
| Noise clip c | 0.5 | Clip target noise range |
| Explore noise σ | 0.1 | Action exploration std |
| Soft update τ | 0.005 | Target mixing rate |
| Discount γ | 0.99 | Future reward weighting |
| Replay size | 10⁶ | Buffer capacity |
| Batch size | 256 | Minibatch size |
