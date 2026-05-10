# REINFORCE with Baseline Flowchart

> **Paper:** Sutton, R. S. & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*, 2nd Ed., Chapter 13.

```mermaid
graph TD
    A["🎯 **Start**"] --> B["Initialize policy π_θ(a|s) and baseline V_w(s)"]

    subgraph Two Networks
        B --> C1["Policy network: π_θ(a|s) — outputs action distribution"]
        B --> C2["Baseline network: V_w(s) — estimates state value"]
    end

    C1 --> D{"Episode < max_episodes?"}
    C2 --> D
    D -->|Yes| E["🏃 Collect complete trajectory"]

    subgraph Trajectory Collection
        E --> F["Sample a_t ~ π_θ(·|s_t), execute, store (s_t, a_t, r_t)"]
        F --> G{"Episode done?"}
        G -->|No| F
        G -->|Yes| H["τ = (s₀, a₀, r₀, …, s_T)"]
    end

    H --> I["💰 Compute discounted returns G_t"]

    subgraph Return Computation
        I --> J["G_t = Σ_{k=0}^{T-t} γᵏ · r_{t+k}"]
    end

    J --> K["📉 Compute advantage (return - baseline)"]

    subgraph Advantage Estimation
        K --> L["A_t = G_t - V_w(s_t)"]
        L --> M["Positive A_t → action was better than expected"]
        M --> N["Negative A_t → action was worse than expected"]
    end

    N --> O["📐 Compute losses"]

    subgraph Loss Functions
        O --> P["Policy loss: L_π = -Σ_t A_t · log π_θ(a_t|s_t)"]
        O --> Q["Baseline loss: L_V = Σ_t (G_t - V_w(s_t))²"]
    end

    P --> R["🔧 Dual gradient updates"]
    Q --> R

    subgraph Parameter Updates
        R --> S1["θ ← θ + α_π · ∇_θ J(θ)"]
        R --> S2["w ← w - α_v · ∇_w L_V"]
        S1 --> T["Baseline reduces variance, no bias introduced"]
        S2 --> T
    end

    T --> D
    D -->|No| U["✅ Return trained policy π_θ"]

    style A fill:#e1f5fe
    style U fill:#c8e6c9
    style H fill:#fff9c4
    style J fill:#fff9c4
    style L fill:#fff9c4
    style P fill:#fff9c4
    style Q fill:#fff9c4
    style S1 fill:#fff9c4
    style S2 fill:#fff9c4
    style T fill:#e8f5e9
```

## Key Properties

| Property | Detail |
|----------|--------|
| **Policy Type** | Stochastic, parameterized by θ |
| **Baseline** | Learned state-value function V_w(s) |
| **Variance Reduction** | Significant — removes irrelevant constant shifts |
| **Bias** | Unchanged — E[(G - V)∇log π] = E[G·∇log π] |
| **Update Frequency** | Once per episode (on-policy) |
| **Networks** | 2 — policy π_θ + baseline V_w |

## Why the Baseline Works

Mathematically: **E[(G_t - b(s_t)) · ∇log π(a_t|s_t)] = E[G_t · ∇log π(a_t|s_t)]**

The baseline term integrates to zero in expectation because:
```
E[b(s_t) · ∇log π(a_t|s_t)] = b(s_t) · Σ π(a|s_t)·∇log π(a|s_t) = b(s_t) · ∇Σ π(a|s_t) = b(s_t) · ∇1 = 0
```

So the **expected gradient is identical**, but the **variance is much lower** — leading to faster, more stable convergence.
