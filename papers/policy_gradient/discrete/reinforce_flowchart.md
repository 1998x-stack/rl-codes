# REINFORCE Algorithm Flowchart

> **Paper:** Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.* Machine Learning, 8(3-4), 229–256.

```mermaid
graph TD
    A["🎯 **Start**"] --> B["Initialize policy network π_θ(a|s) with random θ"]
    B --> C{"Episode < max_episodes?"}
    C -->|Yes| D["🏃 Collect complete episode trajectory"]

    subgraph Trajectory Collection
        D --> E["Observe initial state s₀"]
        E --> F["Sample action a_t ~ π_θ(·|s_t)"]
        F --> G["Execute a_t, receive reward r_t and next state s_{t+1}"]
        G --> H{"Episode terminated?"}
        H -->|No| F
        H -->|Yes| I["Store trajectory τ = (s₀, a₀, r₀, …, s_T)"]
    end

    I --> J["💰 Compute discounted returns"]

    subgraph Return Computation
        J --> K["For each timestep t: G_t = Σ γᵏ · r_{t+k}"]
        K --> L["G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + … + γ^{T-t}·r_T"]
    end

    L --> M["📐 Compute policy gradient loss"]

    subgraph Loss Function
        M --> N["L(θ) = -Σ_t G_t · log π_θ(a_t | s_t)"]
        N --> O["∇_θ J(θ) = E[G_t · ∇_θ log π_θ(a_t|s_t)]"]
    end

    O --> P["🔧 Gradient ascent update"]

    subgraph Parameter Update
        P --> Q["θ ← θ + α · ∇_θ J(θ)"]
        Q --> R["α = learning rate"]
    end

    R --> C
    C -->|No| S["✅ Return trained policy π_θ"]

    style A fill:#e1f5fe
    style S fill:#c8e6c9
    style I fill:#fff9c4
    style L fill:#fff9c4
    style N fill:#fff9c4
    style Q fill:#fff9c4
```

## Key Properties

| Property | Detail |
|----------|--------|
| **Policy Type** | Stochastic, parameterized by θ |
| **Gradient Estimator** | Monte Carlo (full episode returns) |
| **Bias-Variance** | Unbiased but high variance |
| **Update Frequency** | Once per episode (on-policy) |
| **Discount Factor** | γ ∈ [0, 1), controls future reward weighting |

## Intuition

REINFORCE pushes actions that lead to **higher returns** up the probability gradient. If an episode yielded good rewards, the actions taken become more likely; if bad, they become less likely. The core insight: `∇J(θ) = E[∇log π(a|s) · G]` — gradient of log-probability weighted by return.
