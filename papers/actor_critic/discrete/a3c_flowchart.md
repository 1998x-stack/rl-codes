# A3C — Asynchronous Advantage Actor-Critic Flowchart

> **Paper:** Mnih et al. 2016 — "Asynchronous Methods for Deep RL"
> **Action space:** Discrete (categorical distribution)
> **Key idea:** Multiple async workers with local networks → push gradients → pull updated params

```mermaid
graph TD
    %% ==================== GLOBAL NETWORK ====================
    subgraph GLOBAL["🌐 Global Network (shared)"]
        G1["Global θ (Actor params)"]
        G2["Global ψ (Critic params)"]
        G3["Shared optimiser state\n(Adam moments)"]
    end

    %% ==================== WORKERS ====================
    subgraph W1["👤 Worker 1 (local copy)"]
        direction TB
        W1A["θ₁ ← θ (pull global)"]
        W1B["ψ₁ ← ψ (pull global)"]
        W1C["Local rollout: T steps\non env₁ → trajectory τ₁"]
        W1D["Compute n-step return:\nRₜ = Σ γⁱ·rₜ₊ᵢ + γⁿ·V(sₜ₊ₙ)"]
        W1E["Advantage: Aₜ = Rₜ − V(sₜ; ψ₁)"]
        W1F["L_actor = −Σ Aₜ·log π(aₜ|sₜ; θ₁)"]
        W1G["L_critic = Σ (Rₜ − V(sₜ; ψ₁))²"]
        W1H["Compute gradients:\n∇θ₁, ∇ψ₁"]
        W1I["Asynchronously push\n∇θ₁ → θ, ∇ψ₁ → ψ"]
    end

    subgraph W2["👤 Worker 2 (local copy)"]
        direction TB
        W2A["θ₂ ← θ (pull global)"]
        W2B["ψ₂ ← ψ (pull global)"]
        W2C["Local rollout: T steps\non env₂ → trajectory τ₂"]
        W2D["Compute n-step return:\nRₜ = Σ γⁱ·rₜ₊ᵢ + γⁿ·V(sₜ₊ₙ)"]
        W2E["Advantage: Aₜ = Rₜ − V(sₜ; ψ₂)"]
        W2F["L_actor = −Σ Aₜ·log π(aₜ|sₜ; θ₂)"]
        W2G["L_critic = Σ (Rₜ − V(sₜ; ψ₂))²"]
        W2H["Compute gradients:\n∇θ₂, ∇ψ₂"]
        W2I["Asynchronously push\n∇θ₂ → θ, ∇ψ₂ → ψ"]
    end

    subgraph W3["👤 Worker 3 (local copy)"]
        direction TB
        W3A["θ₃ ← θ (pull global)"]
        W3B["ψ₃ ← ψ (pull global)"]
        W3C["Local rollout: T steps\non env₃ → trajectory τ₃"]
        W3D["Compute n-step return"]
        W3E["Advantage: Aₜ = Rₜ − V(sₜ; ψ₃)"]
        W3F["L_actor / L_critic"]
        W3G["Compute gradients:\n∇θ₃, ∇ψ₃"]
        W3I["Asynchronously push\n∇θ₃ → θ, ∇ψ₃ → ψ"]
    end

    subgraph W4["👤 Worker 4 (local copy)"]
        direction TB
        W4A["θ₄ ← θ (pull global)"]
        W4B["ψ₄ ← ψ (pull global)"]
        W4C["Local rollout: T steps\non env₄ → trajectory τ₄"]
        W4D["Compute n-step return"]
        W4E["Advantage: Aₜ = Rₜ − V(sₜ; ψ₄)"]
        W4F["L_actor / L_critic"]
        W4G["Compute gradients:\n∇θ₄, ∇ψ₄"]
        W4I["Asynchronously push\n∇θ₄ → θ, ∇ψ₄ → ψ"]
    end

    %% ==================== WORKER INTERNAL FLOWS ====================
    W1A --> W1C
    W1B --> W1C
    W1C --> W1D
    W1D --> W1E
    W1E --> W1F
    W1E --> W1G
    W1F --> W1H
    W1G --> W1H
    W1H --> W1I

    W2A --> W2C
    W2B --> W2C
    W2C --> W2D
    W2D --> W2E
    W2E --> W2F
    W2E --> W2G
    W2F --> W2H
    W2G --> W2H
    W2H --> W2I

    W3A --> W3C
    W3B --> W3C
    W3C --> W3D
    W3D --> W3E
    W3E --> W3F
    W3E --> W3G
    W3F --> W3G
    W3G --> W3I

    W4A --> W4C
    W4B --> W4C
    W4C --> W4D
    W4D --> W4E
    W4E --> W4F
    W4E --> W4G
    W4F --> W4G
    W4G --> W4I

    %% ==================== GRADIENT PUSH (dashed) ====================
    W1I -.->|"push ∇"| G1
    W1I -.->|"push ∇"| G2
    W2I -.->|"push ∇"| G1
    W2I -.->|"push ∇"| G2
    W3I -.->|"push ∇"| G1
    W3I -.->|"push ∇"| G2
    W4I -.->|"push ∇"| G1
    W4I -.->|"push ∇"| G2

    %% ==================== PARAM PULL (dotted) ====================
    G1 -.->|"pull θ"| W1A
    G1 -.->|"pull θ"| W2A
    G1 -.->|"pull θ"| W3A
    G1 -.->|"pull θ"| W4A
    G2 -.->|"pull ψ"| W1B
    G2 -.->|"pull ψ"| W2B
    G2 -.->|"pull ψ"| W3B
    G2 -.->|"pull ψ"| W4B

    %% ==================== STYLE ====================
    classDef global fill:#FFF9C4,stroke:#F9A825
    classDef worker fill:#E3F2FD,stroke:#1976D2
    class GLOBAL global
    class W1 worker
    class W2 worker
    class W3 worker
    class W4 worker
```

## Key Components

| Component | Formula | Purpose |
|-----------|---------|---------|
| **n-step return** | Rₜ = Σᵢ₌₀ⁿ⁻¹ γⁱ·rₜ₊ᵢ + γⁿ·V(sₜ₊ₙ) | Balances bias-variance trade-off between 1-step TD and Monte Carlo |
| **Advantage** | Aₜ = Rₜ − V(sₜ) | Measures how much better the taken action was vs. average |
| **Actor loss** | −Σ Aₜ·log π(aₜ\|sₜ) | Policy gradient update |
| **Critic loss** | Σ (Rₜ − V(sₜ))² | Value function regression |
| **Async push** | θ ← θ − lr·∇θ | Worker gradients applied to global without waiting |

## Asynchronous Protocol

```
Worker i loop:
  1. θᵢ ← θ_global        (read latest global params)
  2. ψᵢ ← ψ_global
  3. Run T steps in envᵢ   (collect trajectory)
  4. Compute n-step returns & advantages
  5. Compute ∇θᵢ, ∇ψᵢ      (local gradients)
  6. Apply to global: θ ← θ − lr·∇θᵢ  (async — may race with other workers)
  7. Repeat
```

**Gradient staleness** is inherent: by the time a worker pushes, global params may have been updated by other workers. This acts as implicit regularisation but can also cause instability.
