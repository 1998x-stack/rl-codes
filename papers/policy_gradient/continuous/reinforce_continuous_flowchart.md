# REINFORCE for Continuous Actions Flowchart

> **Paper:** Williams, R. J. (1992). *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning.* (Extended to continuous action spaces)

```mermaid
graph TD
    A["🎯 **Start**"] --> B["Initialize policy network π_θ(a|s)"]

    subgraph Continuous Policy Network
        B --> C1["Network outputs two heads from state s"]
        C1 --> C2["Head 1: μ(s) — mean of Gaussian"]
        C1 --> C3["Head 2: σ(s) or σ — standard deviation"]
        C2 --> C4["π(a|s) = N(a; μ(s), σ²(s))"]
        C3 --> C4
    end

    C4 --> D{"Episode < max_episodes?"}
    D -->|Yes| E["🏃 Collect episode trajectory"]

    subgraph Trajectory with Continuous Actions
        E --> F["Observe state s_t"]
        F --> G["Network computes μ(s_t), σ(s_t)"]
        G --> H["Sample action a_t ~ N(μ(s_t), σ²(s_t))"]
        H --> I["Clip action: a_t ← clip(a_t, a_min, a_max)"]
        I --> J["Execute a_t, receive (r_t, s_{t+1})"]
        J --> K{"Episode done?"}
        K -->|No| F
        K -->|Yes| L["τ = (s₀, a₀, r₀, …, s_T)"]
    end

    L --> M["💰 Compute discounted returns"]

    subgraph Return Computation
        M --> N["G_t = Σ_{k=0}^{T-t} γᵏ · r_{t+k}"]
    end

    N --> O["📐 Compute Gaussian log-probabilities"]

    subgraph Log-Probability for Gaussian
        O --> P["log π(a|s) = -½·log(2πσ²) - (a - μ(s))² / (2σ²)"]
        P --> Q["For multivariate: sum over action dimensions"]
        Q --> R["log π = Σ_i [-½·log(2πσ_i²) - (a_i - μ_i)² / (2σ_i²)]"]
    end

    R --> S["📐 Compute policy gradient loss"]

    subgraph Loss Function
        S --> T["L(θ) = -Σ_t G_t · log π_θ(a_t|s_t)"]
        T --> U["∇_θ J = E[G_t · ∇_θ log N(a_t; μ_θ(s_t), σ²_θ(s_t))]"]
    end

    U --> V["🔧 Gradient ascent update"]

    subgraph Parameter Update
        V --> W["θ ← θ + α · ∇_θ J(θ)"]
        W --> X["Both μ-network and σ-network are updated"]
    end

    X --> D
    D -->|No| Y["✅ Return trained continuous policy π_θ"]

    style A fill:#e1f5fe
    style Y fill:#c8e6c9
    style L fill:#fff9c4
    style N fill:#fff9c4
    style P fill:#fff9c4
    style T fill:#fff9c4
    style W fill:#fff9c4
    style I fill:#fff3e0
```

## Key Properties

| Property | Detail |
|----------|--------|
| **Action Space** | Continuous (ℝⁿ) |
| **Policy Distribution** | Gaussian N(μ(s), σ²(s)) |
| **Network Outputs** | μ(s) (mean) and σ(s) (std) — two heads |
| **Action Sampling** | a ~ N(μ(s), σ²), then clip to valid range |
| **Log-Prob Formula** | -½log(2πσ²) - (a-μ)²/(2σ²) per dimension |
| **Variance Handling** | σ can be state-dependent or learned global parameter |
| **Bias-Variance** | Unbiased but high variance (like discrete REINFORCE) |

## Continuous vs Discrete

| Aspect | Discrete REINFORCE | Continuous REINFORCE |
|--------|-------------------|---------------------|
| **Action Space** | Finite set {a₁, ..., aₙ} | Continuous ℝⁿ |
| **Output Layer** | Softmax (probabilities) | μ + σ (Gaussian params) |
| **Sampling** | Categorical sample | Gaussian sample |
| **Log-Prob** | log(softmax_i) | Gaussian log-density |
| **Exploration** | Inherent in softmax | Inherent in σ + reparameterization |

## Important Detail: Action Clipping

Actions sampled from a Gaussian are **unbounded**, but most environments have bounded action spaces [-1, 1] or [a_min, a_max]. Clipping changes the effective distribution, so a more principled approach is to use a **squashed Gaussian** (tanh-transform) as in SAC/PPO.
