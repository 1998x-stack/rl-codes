# TQC — Truncated Quantile Critics

> **Paper:** Akimov et al. 2021, *"Controlling Overestimation Bias with Truncated Mixture Critic for Model-Free Off-Policy Deep Reinforcement Learning"*
>
> **Key Insight:** Instead of 2 critics (TD3), use **N critics (N=5)** and **truncate the top k Q-values (k=2)** before computing the target. Combined with quantile regression and entropy regularization — the most aggressive overestimation control in the DDPG family.

## Core Mechanism

```
┌──────────────────────────────────────────────────────────┐
│  N Critics (N=5) → Q₁, Q₂, Q₃, Q₄, Q₅                   │
│                                                          │
│  1. Sort Q-values: Q(1) ≤ Q(2) ≤ ... ≤ Q(N)             │
│  2. Drop top k: keep Q(1), ..., Q(N−k)                  │
│  3. Average remaining: Q_target = mean(Q(1),...,Q(N−k)) │
│                                                          │
│  Example: N=5, k=2 → keep lowest 3 of 5 Q-values         │
│  → Much tighter bound than TD3's min(Q₁, Q₂)             │
└──────────────────────────────────────────────────────────┘
```

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor π<sub>θ</sub>\nSAC-style Gaussian + tanh"]
        A2["Initialize N Quantile Critics\nQ<sub>φ1</sub>, ..., Q<sub>φN</sub> (N=5)"]
        A3["Initialize N Target Critics\nQ̂<sub>φ̄1</sub>, ..., Q̂<sub>φ̄N</sub>"]
        A4["Initialize temperature α\n(auto-tuned)"]
        A5["Empty Replay Buffer 𝒟"]
    end

    subgraph INTERACT["🎲 Environment Interaction"]
        B1["Observe state s"]
        B2["Sample a ~ π<sub>θ</sub>(·|s)"]
        B3["Execute a, observe r, s'"]
        B4["Store (s, a, r, s') in 𝒟"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph Q_UPDATE["📐 Truncated Quantile Critic Update"]
        C1["Sample batch from 𝒟"]
        C2["Sample a' ~ π<sub>θ</sub>(·|s')"]
        C3["Add target smoothing noise:\nã' = a' + clip(ε, −c, c)"]
        C4["Evaluate all N target critics:\nQ̂<sub>i</sub>(s', ã') for i=1..N"]
        C5["Sort Q values:\nQ(1) ≤ Q(2) ≤ ... ≤ Q(N)"]
        C6["Truncate top k values:\nKeep Q(1), ..., Q(N−k)"]
        C7["Compute truncated target:\ny = r + γ · mean(Q(1),...,Q(N−k))\n  − α·log π(a'|s')"]
        C8["Update each Q<sub>φi</sub> via\nquantile regression loss"]
        C1 --> C2 --> C3 --> C4 --> C5 --> C6 --> C7 --> C8
    end

    subgraph ACTOR_UPDATE["🎭 Actor Update (delayed)"]
        D1["Delay check: t mod d == 0?"]
        D2["Compute policy gradient:\nJ<sub>π</sub> = E[α·log π(a|s) − Q̄(s,a)]\nwhere Q̄ = mean of kept critics"]
        D3["Gradient ascent on θ"]
        D4["Soft update target networks:\nQ̂<sub>i</sub> ← τQ<sub>i</sub> + (1−τ)Q̂<sub>i</sub>"]
        D5["Auto-tune α"]
        D1 -->|Yes| D2
        D1 -->|No| D6["Skip actor update"]
        D2 --> D3 --> D4 --> D5
    end

    subgraph LOOP["🔁 Loop"]
        E1["Repeat until convergence"]
    end

    INIT --> INTERACT
    INTERACT --> C1
    C8 --> D1
    D5 --> E1
    D6 --> E1
    E1 -->|continue| B1

    style INIT fill:#e8f5e9
    style INTERACT fill:#e3f2fd
    style Q_UPDATE fill:#fff3e0
    style ACTOR_UPDATE fill:#fce4ec
    style LOOP fill:#f3e5f5
```

## Overestimation Control Comparison

| Method | Critics Used | Strategy | Bias Control |
|---|---|---|---|
| DDPG | 1 | None | ❌ Worst |
| TD3 | 2 | min(Q₁, Q₂) | ✅ Good |
| TQC | 5 (keep 3) | truncate top k=2 | 🔥 Best |

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| N critics | 5 | Total critic networks |
| k truncated | 2 | Top Q values dropped |
| Quantiles per critic | 25 | Distribution granularity |
| Policy delay d | 2 | Actor update frequency |
| Smoothing noise σ | 0.2 | Target noise std |
| Soft update τ | 0.005 | Target mixing rate |
| Temperature α | auto | Entropy regularization |
| Replay size | 10⁶ | Buffer capacity |
| Batch size | 256 | Minibatch size |
