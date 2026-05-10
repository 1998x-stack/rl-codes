# SAC v2 — Soft Actor-Critic (Continuous, no Value network)

> **Paper:** Haarnoja et al. 2018, *"Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor"*
>
> **Key Insight:** Maximizes expected return **plus** policy entropy, yielding exploration that emerges naturally. Twin critics + no Value network = simpler, more stable than v1.

## Objective

$$J(π) = \mathbb{E}_{a∼π}\left[\sum_{t} γ^t\left(r(s_t,a_t) + α·H(π(·|s_t))\right)\right]$$

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor π<sub>θ</sub>\nGaussian + tanh squashing"]
        A2["Initialize Critic Q<sub>φ1</sub>"]
        A3["Initialize Critic Q<sub>φ2</sub>"]
        A4["Initialize Target Q̂<sub>φ̄1</sub> ← Q<sub>φ1</sub>"]
        A5["Initialize Target Q̂<sub>φ̄2</sub> ← Q<sub>φ2</sub>"]
        A6["Initialize temperature α\n(auto-tuned or fixed)"]
        A7["Empty Replay Buffer 𝒟"]
    end

    subgraph INTERACT["🎲 Environment Interaction (per step)"]
        B1["Observe state s"]
        B2["Sample action a ~ π<sub>θ</sub>(·|s)"]
        B3["Execute a, observe r, s'"]
        B4["Store (s, a, r, s') in 𝒟"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph Q_UPDATE["📐 Critic Update"]
        C1["Sample batch (s, a, r, s') from 𝒟"]
        C2["Sample a' ~ π<sub>θ</sub>(·|s')"]
        C3["Compute target:\ny = r + γ( min<sub>i</sub> Q̂<sub>φ̄i</sub>(s', a') − α·log π<sub>θ</sub>(a'|s') )"]
        C4["Update Q<sub>φi</sub> via MSE:\nL<sub>Q</sub> = (Q<sub>φi</sub>(s,a) − y)²"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph ACTOR_UPDATE["🎭 Actor (Policy) Update"]
        D1["Sample actions a ~ π<sub>θ</sub>(·|s)"]
        D2["Compute policy objective:\nJ<sub>π</sub>(θ) = E[α·log π<sub>θ</sub>(a|s) − min<sub>i</sub> Q<sub>φi</sub>(s,a)]"]
        D3["Gradient descent on θ"]
        D1 --> D2 --> D3
    end

    subgraph TEMP_UPDATE["🌡️ Temperature (α) Update"]
        E1["Compute entropy error:\nf(α) = E[−log π<sub>θ</sub>(a|s) − H_target]"]
        E2["Gradient ascent on α\n(if auto-tuning enabled)"]
        E1 --> E2
    end

    subgraph TARGET["🎯 Soft Target Update"]
        F1["Q̂<sub>φ̄i</sub> ← τ·Q<sub>φi</sub> + (1−τ)·Q̂<sub>φ̄i</sub>\n(τ ≈ 0.005)"]
    end

    subgraph LOOP["🔁 Loop"]
        G1["Repeat every step\n(until convergence)"]
    end

    INIT --> INTERACT
    INTERACT --> C1
    C4 --> D1
    D3 --> E1
    E2 --> F1
    F1 --> G1
    G1 -->|continue| B1

    style INIT fill:#e8f5e9
    style INTERACT fill:#e3f2fd
    style Q_UPDATE fill:#fff3e0
    style ACTOR_UPDATE fill:#fce4ec
    style TEMP_UPDATE fill:#f3e5f5
    style TARGET fill:#e0f2f1
```

## Key Differences from SAC-v1

| Aspect | SAC-v1 | SAC-v2 (this version) |
|---|---|---|
| Value network V(s) | ✅ Yes | ❌ Removed |
| Target networks | Q + V targets | Only Q targets |
| Update order | V → Q → π | Q → π (simpler) |

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| Temperature α | auto (target: −\|A\|) | Entropy regularization weight |
| Soft update τ | 0.005 | Target network mixing rate |
| Discount γ | 0.99 | Future reward weighting |
| Replay size | 10⁶ | Buffer capacity |
| Batch size | 256 | Minibatch SGD size |
| Hidden layers | 2×256 | Network architecture |
