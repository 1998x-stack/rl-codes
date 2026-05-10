# ACKTR (Actor-Critic with Kronecker-Factored Trust Region) Flowchart

> **Paper:** Wu, Y., Mansimov, E., Grosse, R. B., Liao, S., & Ba, J. (2017). *Scalable Trust-Region Method for Deep Reinforcement Learning using Kronecker-Factored Approximations.* NeurIPS 2017.

```mermaid
graph TD
    A["🎯 **Start**"] --> B["Initialize actor π_θ and critic V_φ networks"]

    subgraph Actor-Critic Architecture
        B --> C1["Actor network π_θ(a|s) — policy"]
        B --> C2["Critic network V_φ(s) — value function"]
    end

    C1 --> D{"Timestep < max_steps?"}
    C2 --> D
    D -->|Yes| E["🏃 Sample trajectory steps"]

    subgraph Data Collection
        E --> F["Sample a_t ~ π_θ(·|s_t)"]
        F --> G["Execute a_t, observe (r_t, s_{t+1})"]
        G --> H["Store (s_t, a_t, r_t, s_{t+1}) in rollout buffer"]
        H --> D
    end

    D -->|Rollout complete| I["📊 Compute advantages"]

    subgraph Advantage Estimation
        I --> J["Compute GAE (Generalized Advantage Estimation)"]
        J --> K["A_t = δ_t + (γλ)δ_{t+1} + …"]
        K --> L["δ_t = r_t + γV_φ(s_{t+1}) - V_φ(s_t)"]
    end

    L --> M["🧮 Compute Fisher Information Matrix F"]

    subgraph Fisher Information
        M --> N["F = E_{s~d_π, a~π_θ}[∇log π_θ(a|s) · ∇log π_θ(a|s)ᵀ]"]
        N --> O["F measures curvature of policy KL divergence"]
        O --> P["F ≈ H (Hessian) of KL — natural gradient uses F⁻¹"]
    end

    P --> Q["⚡ K-FAC: Kronecker-Factor Approximation"]

    subgraph K-FAC Decomposition
        Q --> R["Each layer l: F_l ≈ A_l ⊗ B_l"]
        R --> S["A_l: input activations covariance"]
        R --> T["B_l: output backprop gradient covariance"]
        S --> U["A_l ∈ ℝ^{n×n}, B_l ∈ ℝ^{m×m} — much smaller than full F"]
        T --> U
        U --> V["F⁻¹ ≈ A⁻¹ ⊗ B⁻¹ — efficient Kronecker inverse"]
    end

    V --> W["🎯 Compute Natural Gradient"]

    subgraph Natural Gradient Step
        W --> X["g_nat = F⁻¹ · g = (A⁻¹ ⊗ B⁻¹) · g"]
        X --> Y["g = ∇_θ J(θ) — standard policy gradient"]
        Y --> Z["Natural gradient accounts for parameterization geometry"]
    end

    Z --> AA["🛡️ Trust-Region Constraint"]

    subgraph Trust Region
        AA --> AB["Compute KL divergence: KL(π_θ_old || π_θ_new)"]
        AB --> AC{"KL < δ (trust-region radius)?"}
        AC -->|No, too large| AD["Scale down step: multiply by damping factor"]
        AC -->|Yes| AE["Accept natural gradient step"]
        AD --> AE
    end

    AE --> AF["🔧 Parameter Updates"]

    subgraph Dual Updates
        AF --> AG["Actor: θ ← θ + α · g_nat (K-FAC natural gradient)"]
        AF --> AH["Critic: φ ← φ - α · ∇_φ L_V (standard gradient)"]
    end

    AG --> AI["🔄 Roll damping parameter based on KL"]
    AH --> AI
    AI --> D
    D -->|Max steps reached| AJ["✅ Return trained policy π_θ"]

    style A fill:#e1f5fe
    style AJ fill:#c8e6c9
    style H fill:#fff9c4
    style J fill:#fff9c4
    style N fill:#fff9c4
    style R fill:#fff9c4
    style V fill:#fff9c4
    style X fill:#fff9c4
    style AB fill:#fff9c4
    style AG fill:#fff9c4
    style AH fill:#fff9c4
```

## Key Properties

| Property | Detail |
|----------|--------|
| **Policy Type** | Stochastic (discrete) or Gaussian (continuous) |
| **Core Innovation** | Natural gradient with K-FAC approximation |
| **Fisher Approximation** | Kronecker product: F_l ≈ A_l ⊗ B_l per layer |
| **Trust Region** | KL divergence constraint, adaptive damping |
| **Advantage Estimator** | GAE (Generalized Advantage Estimation) |
| **Networks** | Actor π_θ + Critic V_φ |
| **Complexity** | O(n² + m²) vs O((nm)²) for full Fisher |

## Why K-FAC?

The **natural gradient** ∇̂J = F⁻¹∇J corrects for the fact that standard gradient descent is sensitive to parameterization. But computing F⁻¹ for large networks is intractable. K-FAC exploits the structure of neural network layers: the Fisher for a fully-connected layer can be **approximated as a Kronecker product** of two small matrices, making inversion **orders of magnitude cheaper** while still capturing the essential geometry.
