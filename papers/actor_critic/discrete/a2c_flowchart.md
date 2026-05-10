# A2C — Advantage Actor-Critic Flowchart

> **Paper:** Mnih et al. 2016 — "Asynchronous Methods for Deep RL" (synchronous variant)
> **Action space:** Discrete (categorical distribution)

```mermaid
graph TD
    %% ==================== INITIALISATION ====================
    subgraph INIT["🔧 Initialisation"]
        A["Randomly initialise\nθ (Actor params) and ψ (Critic params)"]
        B["Set hyper-parameters:\nγ, λ, lr, T (rollout steps)"]
        A --> B
        B --> C["Create N parallel envs\n(sync single-env simulation)"]
    end

    %% ==================== EPISODE LOOP ====================
    C --> D{"Episode loop"}

    subgraph ROLLOUT["🎲 Trajectory Collection (T steps)"]
        D --> E["Reset envs → get initial states s₀"]
        E --> F["For t = 0 … T-1:"]
        F --> G["Actor: π(aₜ | sₜ; θ) = Categorical(softmax)"]
        G --> H["Sample action aₜ ~ π(· | sₜ)"]
        H --> I["Execute aₜ → observe rₜ, sₜ₊₁, done"]
        I --> J["Critic: V(sₜ; ψ), V(sₜ₊₁; ψ)"]
        J --> K["Store (sₜ, aₜ, rₜ, sₜ₊₁, done) in buffer"]
        K --> L{"t < T-1 ?"}
        L -- Yes --> F
        L -- No --> M["Rollout complete:\n{s, a, r, s', done}₍₀…T₋₁₎"]
    end

    subgraph ADV["📐 Advantage Computation"]
        M --> N["Compute returns:\nRₜ = rₜ + γ·V(sₜ₊₁)·(1-done)"]
        N --> O["Advantage Aₜ = rₜ + γ·V(sₜ₊₁)·(1-done) - V(sₜ)"]
        O --> P["Optional: GAE\nAₜ = δₜ + (γλ)·δₜ₊₁ + …\nwhere δₜ = rₜ + γV(sₜ₊₁) - V(sₜ)"]
    end

    subgraph LOSS["📉 Loss Computation"]
        P --> Q["🎭 Actor Loss (policy gradient):\nL_actor = -Σ Aₜ · log π(aₜ | sₜ; θ)"]
        P --> R["🎯 Critic Loss (value MSE):\nL_critic = Σ (Rₜ - V(sₜ; ψ))²"]
        Q --> S["Entropy bonus (optional):\nL_entropy = -Σ H(π(·|sₜ))"]
        R --> S
        S --> T["Total Loss:\nL = L_actor + c₁·L_critic - c₂·L_entropy"]
    end

    subgraph UPDATE["⚙️ Gradient Update"]
        T --> U["∇θ ← ∇_θ L_actor\n∇ψ ← ∇_ψ L_critic"]
        U --> V["θ ← θ - lr_actor · ∇θ\nψ ← ψ - lr_critic · ∇ψ"]
        V --> W["Clear buffer"]
    end

    %% ==================== TERMINATION ====================
    W --> X{"Converged or\nmax episodes?"}
    X -- No --> D
    X -- Yes --> Y["✅ Trained Actor π(·|s; θ*)\n   Trained Critic V(s; ψ*)"]

    %% ==================== STYLE ====================
    classDef init fill:#E8F5E9,stroke:#4CAF50
    classDef rollout fill:#E3F2FD,stroke:#2196F3
    classDef advantage fill:#FFF3E0,stroke:#FF9800
    classDef loss fill:#FCE4EC,stroke:#E91E63
    classDef update fill:#F3E5F5,stroke:#9C27B0
    classDef term fill:#E0F2F1,stroke:#009688
    class INIT init
    class ROLLOUT rollout
    class ADV advantage
    class LOSS loss
    class UPDATE update
```

## Key Components

| Component | Formula | Purpose |
|-----------|---------|---------|
| **Advantage** | A(s,a) = r + γV(s') − V(s) | Measures how much better an action is than expected |
| **Actor loss** | −A · log π(a\|s) | Policy gradient — increase probability of good actions |
| **Critic loss** | (V(s) − R)² | Value function regression — improve state-value estimates |
| **Entropy bonus** | H(π) = −Σ π·log π | Encourages exploration, prevents premature convergence |
| **Return** | Rₜ = rₜ + γV(sₜ₊₁) | Bootstrapped target for value learning |

## Architecture Note

A2C uses a **shared or separate** Actor-Critic network:
- **Shared trunk:** common feature extractor → separate policy/value heads (more efficient)
- **Separate networks:** independent Actor and Critic (simpler, more stable for some tasks)

The synchronous variant coordinates N parallel environments by waiting for all to complete T steps before computing advantages and updating — eliminating stale gradients from A3C's async approach.
