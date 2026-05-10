# Discrete SAC — Soft Actor-Critic Flowchart

> **Paper:** Christodoulou 2019 — "Soft Actor-Critic for Discrete Action Settings"
> **Action space:** Discrete (categorical distribution over actions)
> **Key idea:** Maximum entropy RL — maximise returns AND policy entropy

```mermaid
graph TD
    %% ==================== INITIALISATION ====================
    subgraph INIT["🔧 Initialisation"]
        A["Randomly initialise:\nθ (policy network), φ₁, φ₂ (Q-networks)"]
        B["Copy Q-networks for targets:\nφ̄₁ ← φ₁, φ̄₂ ← φ₂"]
        C["Set temperature: α (or auto-tune log α)"]
        D["Initialise replay buffer ℛ"]
        A --> B
        B --> C
        C --> D
    end

    %% ==================== TRAINING LOOP ====================
    D --> E{"Training loop"}

    subgraph ACT["🎲 Action Selection"]
        E --> F["Observe state s"]
        F --> G["Policy: π(a|s; θ) = Categorical(softmax)"]
        G --> H["Sample action a ~ π(·|s)"]
        H --> I["Execute a → r, s', done"]
        I --> J["Store (s, a, r, s', done) in ℛ"]
    end

    subgraph SAMPLE["📦 Sample from Replay Buffer"]
        J --> K["Sample minibatch B = {(s, a, r, s', done)}"]
    end

    subgraph QUPDATE["🎯 Critic (Q-Value) Update"]
        K --> L["Next-state policy: π(a'|s'; θ)"]
        L --> M["Target Q-values for all actions:\nQ_target(a', s') = min(Q₁(s',a'), Q₂(s',a'))"]
        M --> N["Soft state value:\nV(s') = Σ π(a'|s') · (Q_target(a',s') − α·log π(a'|s'))"]
        N --> O["TD targets:\ny = r + γ·(1-done)·V(s')"]
        O --> P["Q-loss:\nL_Qᵢ = MSE(Qᵢ(s,a; φᵢ), y)  for i ∈ {1,2}"]
        P --> Q["Gradient descent:\nφᵢ ← φᵢ − lr·∇L_Qᵢ"]
    end

    subgraph PIUPDATE["🎭 Policy Update"]
        Q --> R["KL divergence loss:\nL_π = Σ π(a|s) · (α·log π(a|s) − Q_min(s,a))"]
        S["Q_min(s,a) = min(Q₁(s,a), Q₂(s,a))"]
        R --> S
        S --> T["Gradient step:\nθ ← θ − lr·∇_θ L_π"]
        T --> U["Stop-gradient through Q\n(Q params frozen in policy update)"]
    end

    subgraph ALPHA["🌡️ Temperature (α) Auto-Tuning"]
        U --> V["Target entropy:\nH̄ = −log(|A|)  (uniform entropy bound)"]
        V --> W["α-loss: L_α = −α · (H(π) − H̄)"]
        W --> X["α ← α − lr·∇_α L_α\n(or: log α ← log α − lr·(H(π) − H̄))"]
        X --> Y["Clamp α to [α_min, α_max]"]
    end

    subgraph SOFT["🔄 Soft Target Update"]
        Y --> Z["φ̄ᵢ ← τ·φᵢ + (1−τ)·φ̄ᵢ  for i ∈ {1,2}"]
        Z --> AA["τ ≈ 0.005 (slow tracking)"]
    end

    %% ==================== TERMINATION ====================
    AA --> AB{"Converged or\nmax steps?"}
    AB -- No --> E
    AB -- Yes --> AC["✅ Optimal stochastic policy π*(·|s)\n   Q-functions Q₁*, Q₂*\n   Temperature α*"]

    %% ==================== STYLE ====================
    classDef init fill:#E8F5E9,stroke:#4CAF50
    classDef act fill:#E3F2FD,stroke:#2196F3
    classDef sample fill:#FFF9C4,stroke:#F9A825
    classDef qupdate fill:#FCE4EC,stroke:#E91E63
    classDef piupdate fill:#F3E5F5,stroke:#9C27B0
    classDef alpha fill:#FFF3E0,stroke:#FF9800
    classDef soft fill:#E0F2F1,stroke:#009688
    class INIT init
    class ACT act
    class SAMPLE sample
    class QUPDATE qupdate
    class PIUPDATE piupdate
    class ALPHA alpha
    class SOFT soft
```

## Key Components

| Component | Formula | Purpose |
|-----------|---------|---------|
| **Policy** | π(a\|s) = softmax(f(s)/α) | Categorical distribution over discrete actions |
| **Soft state value** | V(s) = Σ π(a\|s) · (Q_min(s,a) − α·log π(a\|s)) | Expected Q-value minus entropy bonus |
| **Target Q** | min(Q₁(s',a'), Q₂(s',a')) | Double Q-learning — mitigates overestimation |
| **Policy loss** | Σ π(a\|s) · (α·log π(a\|s) − Q_min(s,a)) | KL divergence — push policy toward exp(Q_min) |
| **Temperature update** | α ← α − lr · (H(π) − H̄) | Auto-tune α to maintain target entropy |
| **Soft update** | φ̄ ← τ·φ + (1−τ)·φ̄ | Slow-moving target networks for stability |

## Discrete vs Continuous SAC Differences

| Aspect | Continuous SAC | Discrete SAC |
|--------|---------------|--------------|
| **Policy output** | Mean + std of Gaussian | Softmax logits over actions |
| **Action sampling** | Reparameterisation trick | Categorical sampling |
| **V(s) computation** | Monte Carlo from actions | Exact expectation over all actions |
| **Q(s,a)** | Query at single (s,a) | Compute for **all** actions (|A| values) |

## Architecture

```
State s
  │
  ├──► Policy Network ──► logits ──► softmax ──► π(a|s)  (|A| probabilities)
  │
  ├──► Q₁ Network ──────► [Q₁(s,a₁), Q₁(s,a₂), …, Q₁(s,a_|A|)]
  │
  └──► Q₂ Network ──────► [Q₂(s,a₁), Q₂(s,a₂), …, Q₂(s,a_|A|)]
                              │
                              └──► Target networks (soft updated)
```
