# Discrete PPO — Proximal Policy Optimization Flowchart

> **Paper:** Schulman et al. 2017 — "Proximal Policy Optimization Algorithms"
> **Action space:** Discrete (categorical distribution)
> **Key idea:** Clipped surrogate objective limits policy change per update

```mermaid
graph TD
    %% ==================== INITIALISATION ====================
    subgraph INIT["🔧 Initialisation"]
        A["Randomly initialise\nθ (policy network) and ψ (value network)"]
        B["Set hyper-parameters:\nγ, λ, ε (clip), K (epochs), lr, batch_size"]
        A --> B
    end

    %% ==================== POLICY LOOP ====================
    B --> C{"Policy iteration loop"}

    subgraph ROLLOUT["🎲 Rollout Collection"]
        C --> D["Reset env → s₀"]
        D --> E["For t = 0 … T-1:"]
        E --> F["Current policy: π_old(aₜ|sₜ) = Categorical(softmax)"]
        F --> G["Sample action aₜ ~ π_old(·|sₜ)"]
        G --> H["Execute aₜ → rₜ, sₜ₊₁, done"]
        H --> I["Store (sₜ, aₜ, rₜ, log π_old, done)"]
        I --> V["Critic: compute V(sₜ) for later"]
        V --> J{"t < T-1 ?"}
        J -- Yes --> E
        J -- No --> K["Full trajectory collected:\n{s, a, r, logπ_old, V}₍₀…T₋₁₎"]
    end

    subgraph GAE["📐 Generalised Advantage Estimation"]
        K --> L["Compute TD residuals:\nδₜ = rₜ + γ·V(sₜ₊₁)·(1-done) − V(sₜ)"]
        L --> M["GAE advantage:\nAₜ = Σ (γλ)ᵏ · δₜ₊ₖ  for k = 0…"]
        M --> N["Value targets:\nV_targetₜ = Aₜ + V(sₜ)"]
    end

    subgraph EPOCHS["🔄 Multiple Epoch Updates (K epochs)"]
        N --> O["For epoch k = 1 … K:"]
        O --> P["Shuffle & minibatch trajectory data"]
        P --> Q["For each minibatch:"]
        
        subgraph PPOCLIP["✂️ PPO-Clip Objective"]
            Q --> R["Ratio: rₜ(θ) = π_θ(aₜ|sₜ) / π_old(aₜ|sₜ)"]
            R --> S["Clipped ratio:\nclip(rₜ, 1−ε, 1+ε)"]
            S --> T["Surrogate term 1: rₜ · Aₜ"]
            S --> U["Surrogate term 2: clip(rₜ) · Aₜ"]
            T --> V2["L_CLIP = min(term1, term2)"]
            U --> V2
        end
        
        subgraph PPOLOSS["📉 Combined PPO Loss"]
            V2 --> W["L = L_CLIP\n    − c₁ · L_value\n    + c₂ · S[entropy]"]
            X["L_value = (V_new(sₜ) − V_target)²"]
            W --> X
            X --> Y["L = mean(L_CLIP − c₁·L_value + c₂·H(π))"]
            Y --> Z["Gradient step:\nθ ← θ + lr · ∇_θ L\nψ ← ψ + lr · ∇_ψ L"]
        end
        
        Z --> AA{"epoch < K ?"}
        AA -- Yes --> O
        AA -- No --> AB["Epochs complete"]
    end

    %% ==================== TERMINATION ====================
    AB --> AC{"Converged or\nmax iterations?"}
    AC -- No --> C
    AC -- Yes --> AD["✅ Optimal policy π*(·|s; θ*)\n   Value function V(s; ψ*)"]

    %% ==================== STYLE ====================
    classDef init fill:#E8F5E9,stroke:#4CAF50
    classDef rollout fill:#E3F2FD,stroke:#2196F3
    classDef gae fill:#FFF3E0,stroke:#FF9800
    classDef epochs fill:#F3E5F5,stroke:#9C27B0
    classDef clip fill:#FFF9C4,stroke:#F9A825
    classDef loss fill:#FCE4EC,stroke:#E91E63
    classDef term fill:#E0F2F1,stroke:#009688
    class INIT init
    class ROLLOUT rollout
    class GAE gae
    class EPOCHS epochs
    class PPOCLIP clip
    class PPOLOSS loss
```

## Key Components

| Component | Formula | Purpose |
|-----------|---------|---------|
| **Probability ratio** | rₜ(θ) = π_θ(aₜ\|sₜ) / π_old(aₜ\|sₜ) | Measures how much the policy changed |
| **Clipped surrogate** | min(rₜ·Aₜ, clip(rₜ,1−ε,1+ε)·Aₜ) | Prevents destructive large policy updates |
| **GAE advantage** | Aₜ = Σ(γλ)ᵏ·δₜ₊ₖ | Low-variance advantage estimates using λ-smoothing |
| **Value loss** | (V_new(s) − V_target)² | Fits value function to observed returns |
| **Entropy bonus** | H(π) = −Σ π·log π | Maintains exploration diversity |

## Typical Hyperparameters

| Parameter | Typical Value | Notes |
|-----------|--------------|-------|
| **ε (clip)** | 0.1 – 0.3 | Smaller = more conservative updates |
| **K (epochs)** | 3 – 10 | Reuse data multiple times per rollout |
| **γ (discount)** | 0.99 | Standard for most tasks |
| **λ (GAE)** | 0.95 | Bias-variance trade-off |
| **lr** | 3e-4 | Adam optimiser |
