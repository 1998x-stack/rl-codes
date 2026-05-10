# SAC v1 — Soft Actor-Critic (with Value Network)

> **Paper:** Haarnoja et al. 2018, *"Soft Actor-Critic Algorithms and Applications"*
>
> **Key Insight:** The original SAC formulation includes a **separate Value network V<sub>ψ</sub>(s)** alongside Actor and twin Q networks. The V network simplifies the Q-target but adds complexity — removed in v2.

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor π<sub>θ</sub>\nGaussian + tanh squashing"]
        A2["Initialize Critic Q<sub>φ1</sub>"]
        A3["Initialize Critic Q<sub>φ2</sub>"]
        A4["Initialize Value V<sub>ψ</sub>"]
        A5["Initialize Target V̂<sub>ψ̄</sub> ← V<sub>ψ</sub>"]
        A6["Initialize temperature α\n(auto-tuned or fixed)"]
        A7["Empty Replay Buffer 𝒟"]
    end

    subgraph INTERACT["🎲 Environment Interaction"]
        B1["Observe state s"]
        B2["Sample action a ~ π<sub>θ</sub>(·|s)"]
        B3["Execute a, observe r, s'"]
        B4["Store (s, a, r, s') in 𝒟"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph V_UPDATE["📊 Value Network Update (FIRST)"]
        C1["Sample batch from 𝒟"]
        C2["Compute V-target:\nV<sub>target</sub> = E<sub>a'~π</sub>[ min<sub>i</sub> Q<sub>φi</sub>(s,a') − α·log π(a'|s) ]"]
        C3["Update V<sub>ψ</sub> via MSE:\nL<sub>V</sub> = (V<sub>ψ</sub>(s) − V<sub>target</sub>)²"]
        C1 --> C2 --> C3
    end

    subgraph Q_UPDATE["📐 Critic Update (SECOND)"]
        D1["Sample batch from 𝒟"]
        D2["Compute Q-target:\ny = r + γ·V̂<sub>ψ̄</sub>(s')"]
        D3["Update Q<sub>φi</sub> via MSE:\nL<sub>Q</sub> = (Q<sub>φi</sub>(s,a) − y)²"]
        D1 --> D2 --> D3
    end

    subgraph ACTOR_UPDATE["🎭 Actor Update (THIRD)"]
        E1["Sample batch from 𝒟"]
        E2["Compute KL divergence target:\nD<sub>KL</sub>(π<sub>θ</sub>(·|s) ‖ exp(Q<sub>ψ</sub>(s,·))/Z(s))"]
        E3["Minimize KL via reparam trick:\nJ<sub>π</sub>(θ) = E[D<sub>KL</sub>]"]
        E4["Gradient descent on θ"]
        E1 --> E2 --> E3 --> E4
    end

    subgraph TARGET["🎯 Soft Target Updates"]
        F1["V̂<sub>ψ̄</sub> ← τ·V<sub>ψ</sub> + (1−τ)·V̂<sub>ψ̄</sub>"]
        F2["Auto-tune α (optional):\nα update to match target entropy"]
    end

    subgraph LOOP["🔁 Loop"]
        G1["Repeat every step\nuntil convergence"]
    end

    INIT --> INTERACT
    INTERACT --> C1
    C3 --> D1
    D3 --> E1
    E4 --> F1
    F1 --> F2
    F2 --> G1
    G1 -->|continue| B1

    style INIT fill:#e8f5e9
    style INTERACT fill:#e3f2fd
    style V_UPDATE fill:#fff9c4
    style Q_UPDATE fill:#fff3e0
    style ACTOR_UPDATE fill:#fce4ec
    style TARGET fill:#e0f2f1
    style LOOP fill:#f3e5f5
```

## Update Order (Critical!)

```
┌──────────────────────────────────────────────┐
│  1️⃣  Update V(s) using Q(s,a)               │
│       ↓                                      │
│  2️⃣  Update Q(s,a) using V̂(s')              │
│       ↓                                      │
│  3️⃣  Update π(a|s) using Q(s,a) + V         │
│       ↓                                      │
│  4️⃣  Soft-update V̂ ← τV + (1−τ)V̂           │
└──────────────────────────────────────────────┘
```

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| Temperature α | auto (target: −\|A\|) | Entropy regularization weight |
| Soft update τ | 0.005 | Target network mixing rate |
| Discount γ | 0.99 | Future reward weighting |
| Replay size | 10⁶ | Buffer capacity |
| Batch size | 256 | Minibatch SGD size |
| Network | 2×256 + V head | 3 networks total |
