# C51 (Categorical DQN)

## Paper Citation

Bellemare, M. G., Dabney, W., & Munos, R. (2017). "A Distributional Perspective on Reinforcement Learning." *Proceedings of ICML 2017*.

## Flowchart

```mermaid
graph TD
    Start((Start)) --> InitDQN[Initialize Q-network with distribution head θ]
    InitDQN --> InitTargetDQN[Initialize target network θ⁻ = θ]
    InitDQN --> InitD[Initialize replay buffer D]
    InitD --> InitParams["Set N=51 atoms, V_min, V_max<br/>Support: Z = {zᵢ = V_min + i·Δz | i = 0,...,N-1}<br/>Δz = (V_max - V_min)/(N-1)"]

    InitParams --> EpLoop[For each episode]

    subgraph Episode Loop
        EpLoop --> Obs[Observe state s]
        Obs --> Epsilon{ε-greedy?}
        Epsilon -->|Random| ActRandom[a = random]
        Epsilon -->|Greedy| ActGreedy[a = argmax_a Σᵢ pᵢ(s,a)·zᵢ]
        ActRandom --> Exec
        ActGreedy --> Exec[Execute a, observe r, s', done]

        subgraph "Network Output: Z-Distribution"
            Exec --> NetOut["Network outputs:<br/>Z(s, a) = {(z₁, p₁), ..., (z_N, p_N)}<br/>pᵢ = P(Z = zᵢ | s, a)"]
        end

        NetOut --> Store[Store (s, a, r, s', done) in D]

        DoneCheck{Episode done?} -->|No| LearnStep
        DoneCheck -->|Yes| NextEp{Continue?}
        NextEp -->|Yes| EpLoop
        NextEp -->|No| End((End))

        subgraph "Distributional Update"
            LearnStep --> Sample[Sample minibatch from D]

            subgraph "Step 1: Compute Target Distribution"
                Sample --> TargetZ["For each transition:<br/>If not done: zⱼ' = r + γ·zⱼ<br/>If done: zⱼ' = r<br/>Projected into [V_min, V_max]"]
            end

            subgraph "Step 2: Projection (Bellemare Projection)"
                TargetZ --> Proj["Project each zⱼ' onto support Z:<br/>For each atom zⱼ', find bounding atoms zᵤ, zᵥ<br/>bⱼ = (zⱼ' - V_min)/Δz<br/>u = floor(bⱼ), v = ceil(bⱼ)<br/>mᵤ += pⱼ·(v - bⱼ)<br/>mᵥ += pⱼ·(bⱼ - u)"]
            end

            subgraph "Step 3: Cross-Entropy Loss & Update"
                Proj --> CELoss["Cross-entropy loss:<br/>D_KL(m || Q(s, a; θ)) = -Σᵢ mᵢ·log pᵢ(s, a; θ)"]
                CELoss --> UpdateC["Gradient descent: θ ← θ - α·∇D_KL"]
            end
        end

        UpdateC --> SyncCheck{Every C steps?}
        SyncCheck -->|Yes| SyncC[θ⁻ ← θ]
        SyncCheck -->|No| ContC[Continue]
        SyncC --> ContC
        ContC --> StepLoop[Next step]
        StepLoop --> Obs
    end
```

## Key Insight

C51 learns the **full probability distribution** of returns Z(s, a) rather than just the expected value Q(s, a). By representing returns as a categorical distribution over 51 fixed "atoms" (support points), it captures uncertainty, multi-modality, and risk in the return distribution. The Bellman operator is applied to the distribution directly, with a projection step mapping target atoms back onto the fixed support. This provides a richer learning signal and often leads to better performance.
