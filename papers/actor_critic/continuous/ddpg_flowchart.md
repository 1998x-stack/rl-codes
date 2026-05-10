# DDPG — Deep Deterministic Policy Gradient

> **Paper:** Lillicrap et al. 2016, *"Continuous Control with Deep Reinforcement Learning"*
>
> **Key Insight:** Extends DQN to continuous action spaces using a **deterministic actor** + **OU noise for exploration** + **soft target updates** — the foundational off-policy continuous AC algorithm.

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor μ<sub>θ</sub>(s)\nDeterministic policy network"]
        A2["Initialize Critic Q<sub>φ</sub>(s, a)"]
        A3["Initialize Target Actor μ'<sub>θ</sub> ← μ<sub>θ</sub>"]
        A4["Initialize Target Critic Q'<sub>φ</sub> ← Q<sub>φ</sub>"]
        A5["Empty Replay Buffer 𝒟"]
        A6["Initialize OU Noise process\n(Ornstein-Uhlenbeck)"]
    end

    subgraph INTERACT["🎲 Environment Interaction"]
        B1["Observe state s"]
        B2["Compute deterministic action:\nμ<sub>θ</sub>(s)"]
        B3["Add exploration noise:\na = μ<sub>θ</sub>(s) + 𝒩<sub>t</sub>\n(Ornstein-Uhlenbeck process)"]
        B4["Execute a, observe r, s'"]
        B5["Store (s, a, r, s') in 𝒟"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph Q_UPDATE["📐 Critic Update"]
        C1["Sample minibatch of N\ntransitions from 𝒟"]
        C2["Compute target action:\na' = μ'<sub>θ</sub>(s')"]
        C3["Compute Q target:\ny<sub>i</sub> = r<sub>i</sub> + γ·Q'<sub>φ</sub>(s'<sub>i</sub>, a')"]
        C4["Update Critic via MSE:\nL = 1/N Σ (Q<sub>φ</sub>(s<sub>i</sub>,a<sub>i</sub>) − y<sub>i</sub>)²"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph ACTOR_UPDATE["🎭 Actor Update"]
        D1["Sample actions via μ<sub>θ</sub>(s)"]
        D2["Compute policy gradient:\n∇<sub>θ</sub>J ≈ E[∇<sub>a</sub>Q<sub>φ</sub>(s,a)|<sub>a=μ(s)</sub> · ∇<sub>θ</sub>μ<sub>θ</sub>(s)]"]
        D3["Gradient ascent on θ\n(maximize Q)"]
        D1 --> D2 --> D3
    end

    subgraph TARGET["🎯 Soft Target Update"]
        E1["μ'<sub>θ</sub> ← τ·μ<sub>θ</sub> + (1−τ)·μ'<sub>θ</sub>"]
        E2["Q'<sub>φ</sub> ← τ·Q<sub>φ</sub> + (1−τ)·Q'<sub>φ</sub>"]
        E3["τ ≈ 0.001 – 0.005\n(slow tracking for stability)"]
    end

    subgraph LOOP["🔁 Loop"]
        F1["Repeat every step\nuntil convergence"]
    end

    INIT --> INTERACT
    INTERACT --> C1
    C4 --> D1
    D3 --> E1
    E1 --> E2
    E2 --> F1
    F1 -->|continue| B1

    style INIT fill:#e8f5e9
    style INTERACT fill:#e3f2fd
    style Q_UPDATE fill:#fff3e0
    style ACTOR_UPDATE fill:#fce4ec
    style TARGET fill:#e0f2f1
    style LOOP fill:#f3e5f5
```

## Deterministic vs Stochastic

| Aspect | DDPG | SAC |
|---|---|---|
| Policy | Deterministic μ(s) | Stochastic π(a\|s) |
| Exploration | OU noise added | Entropy in objective |
| Q networks | Single Q | Twin Q (min) |
| Entropy | ❌ | ✅ |

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| OU noise σ | 0.1 – 0.3 | Exploration noise scale |
| OU noise θ | 0.15 | Mean reversion speed |
| Soft update τ | 0.001 – 0.005 | Target mixing rate |
| Discount γ | 0.99 | Future reward weighting |
| Replay size | 10⁶ | Buffer capacity |
| Batch size | 64 – 256 | Minibatch size |
