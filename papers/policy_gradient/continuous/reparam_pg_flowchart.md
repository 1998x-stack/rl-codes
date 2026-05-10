# Reparameterization Policy Gradient Flowchart

> **Papers:** Kingma, D. P. & Welling, M. (2014). *Auto-Encoding Variational Bayes.* (VAE reparameterization trick) / Schulman, J. et al. (2015). *Gradient Estimation Using Stochastic Computation Graphs.*

```mermaid
graph TD
    A["🎯 **Start**"] --> B["Initialize policy network π_θ(a|s) with reparameterization"]

    subgraph Reparameterized Policy
        B --> C1["Policy outputs distribution parameters from state s"]
        C1 --> C2["μ_θ(s) — mean vector"]
        C1 --> C3["σ_θ(s) — std vector"]
        C2 --> C4["Action: a = μ_θ(s) + σ_θ(s) ⊙ ε"]
        C3 --> C4
        C4 --> C5["ε ~ N(0, I) — FIXED noise, independent of θ"]
    end

    C5 --> D{"Episode/Step < max?"}
    D -->|Yes| E["🏃 Collect trajectory data"]

    subgraph Data Collection with Reparameterization
        E --> F["Observe state s_t"]
        F --> G["Network computes μ_θ(s_t), σ_θ(s_t)"]
        G --> H["Sample ε ~ N(0, I) — external noise"]
        H --> I["Compute a_t = μ_θ(s_t) + σ_θ(s_t) ⊙ ε"]
        I --> J["Execute a_t, receive (r_t, s_{t+1})"]
        J --> K{"Episode done?"}
        K -->|No| F
        K -->|Yes| L["τ = (s₀, a₀, r₀, …, s_T)"]
    end

    L --> M["💰 Compute returns or Q-values"]

    subgraph Return / Advantage
        M --> N["Option 1: MC returns G_t = Σ γᵏ·r_{t+k}"]
        M --> O["Option 2: Q-value from critic Q_φ(s_t, a_t)"]
        M --> P["Option 3: Advantage A_t = Q(s_t,a_t) - V(s_t)"]
    end

    N --> Q["📐 Reparameterized gradient"]
    O --> Q
    P --> Q

    subgraph Gradient Through Sampling
        Q --> R["Key insight: a = g(ε, s, θ) is deterministic given ε"]
        R --> S["∇_θ E[f(a)] = ∇_θ E[f(g(ε, s, θ))] = E[∇_θ f(g(ε, s, θ))]"]
        S --> T["Gradient flows THROUGH the sampling operation!"]
        T --> U["No score function (∇log π) needed"]
    end

    U --> V["📐 Compute loss via deterministic path"]

    subgraph Loss via Reparameterization
        V --> W["For REINFORCE-style: L = -Σ f(a_t) where a_t = μ + σ⊙ε"]
        W --> X["∇_θ L = -Σ ∇_θ f(μ_θ(s_t) + σ_θ(s_t)⊙ε)"]
        X --> Y["Chain rule: ∇_θ f · ∇_θ a = ∇_θ f · (∇_θ μ + ∇_θ σ ⊙ ε)"]
    end

    Y --> Z["🔧 Gradient update"]

    subgraph Parameter Update
        Z --> AA["θ ← θ - α · ∇_θ L(θ)"]
        AA --> AB["Standard backprop through deterministic computation graph"]
    end

    AB --> AC["🔄 Compare: Score Function vs Reparameterization"]

    subgraph Gradient Variance Comparison
        AC --> AD["Score function: ∇log π(a|s) · f(a) — high variance"]
        AC --> AE["Reparameterization: ∇f(μ+σ⊙ε) — low variance"]
        AD --> AF["Uses ∇log π — depends on full probability density"]
        AE --> AG["Uses ∇f directly — leverages structure of f"]
    end

    AF --> D
    AG --> D
    D -->|Max reached| AH["✅ Return trained policy π_θ"]

    style A fill:#e1f5fe
    style AH fill:#c8e6c9
    style L fill:#fff9c4
    style N fill:#fff9c4
    style O fill:#fff9c4
    style P fill:#fff9c4
    style R fill:#fff9c4
    style S fill:#fff9c4
    style T fill:#fff9c4
    style W fill:#fff9c4
    style X fill:#fff9c4
    style AA fill:#fff9c4
    style AD fill:#ffcdd2
    style AE fill:#c8e6c9
```

## Key Properties

| Property | Detail |
|----------|--------|
| **Core Idea** | Separate randomness (ε) from parameters (θ) |
| **Action Formula** | a = μ_θ(s) + σ_θ(s) ⊙ ε, where ε ~ N(0, I) |
| **Gradient Type** | Pathwise derivative (not score function) |
| **Variance** | Significantly lower than REINFORCE/score function |
| **Applicability** | Requires f(a) to be differentiable w.r.t. a |
| **Computation Graph** | Sampling becomes a deterministic node → standard backprop |

## The Reparameterization Trick

### Score Function (REINFORCE) — High Variance
```
∇_θ E_{a~π_θ}[f(a)] = E[∇_θ log π_θ(a|s) · f(a)]
```
- Gradient depends on ∇log π — the **probability density gradient**
- Uses only the **sampled** f(a), not its structure
- High variance because log π can be large and f(a) varies wildly

### Reparameterization — Low Variance
```
a = μ_θ(s) + σ_θ(s) ⊙ ε,  ε ~ N(0, I)
∇_θ E[f(a)] = E_ε[∇_θ f(μ_θ(s) + σ_θ(s) ⊙ ε)]
```
- Gradient flows through the **deterministic computation** f(a)
- Leverages the actual structure of f (e.g., Q-function smoothness)
- Much lower variance, especially when f is smooth

### Visual Intuition
```
Score Function:        θ → [sample a] → f(a)  (gradient blocked at sampling)
Reparameterization:    θ → [compute a = μ+σε] → f(a)  (gradient flows through!)
                        ↑              ↑
                        └─ deterministic ─┘
```
