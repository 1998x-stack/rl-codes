# NAF (Normalized Advantage Function)

> Gu, S. et al. (2016). "Continuous Deep Q-Learning with Model-based Acceleration." *Proceedings of ICML 2016*.

## Flowchart

```mermaid
graph TD
    Start((Start)) --> InitN[Initialize NAF network with random weights θ]
    InitN --> InitTarget[Initialize target network θ⁻ = θ]
    InitTarget --> InitBuf[Initialize replay buffer D]
    InitBuf --> InitNoise[Initialize OU noise process for exploration]

    InitNoise --> EpLoop[For each episode]

    subgraph Episode Loop
        EpLoop --> ResetObs[Observe initial state s₁]
        ResetObs --> StepLoop[For each step t]

        subgraph "Interaction & Exploration"
            StepLoop --> ComputeMu[Compute μ(sₜ) = policy mean]
            ComputeMu --> AddNoise[aₜ = μ(sₜ) + OU_noise]
            AddNoise --> ClipAction[Clip aₜ to [-1, 1]]
            ClipAction --> Execute[Execute action aₜ]
            Execute --> Observe[Observe rₜ, sₜ₊₁, done]
            Observe --> Store[Store (sₜ, aₜ, rₜ, sₜ₊₁, done) in D]
        end

        Store --> Sample[Sample minibatch of size M from D]

        subgraph "NAF Q-Computation"
            Sample --> ComputeV[Compute V(s) from value head]
            ComputeV --> ComputeL[Compute L(s): lower-triangular matrix]
            ComputeL --> ComputeMu2[Compute μ(s): policy mean]
            ComputeMu2 --> ComputeU["Compute u = a - μ(s)"]
            ComputeU --> ComputeLu["Compute Lu = L(s)·u"]
            ComputeLu --> ComputeQ["Q(s,a) = V(s) + (Lu·u) - ½·(Lu)²"]
        end

        ComputeQ --> TargetQ["Target: y = r + γ·Q(s', μ(s'); θ⁻)"]
        TargetQ --> Loss["MSE Loss: L(θ) = E[(y - Q(s,a; θ))²]"]
        Loss --> Updateθ["Gradient descent: θ ← θ - α·∇L(θ)"]

        Updateθ --> SyncCheck{Every C steps?}
        SyncCheck -->|Yes| Sync[θ⁻ ← θ]
        SyncCheck -->|No| Done{Episode done?}
        Sync --> Done

        Done -->|No| StepLoop
        Done -->|Yes| EpLoop
    end

    EpLoop --> Converge{Converged?}
    Converge -->|No| EpLoop
    Converge -->|Yes| End((End))

    classDef start fill:#4A90D9,stroke:#fff,stroke-width:2px,color:#fff
    classDef end fill:#7ED321,stroke:#fff,stroke-width:2px,color:#fff
    classDef process fill:#F5A623,stroke:#333,stroke-width:1px
    classDef decision fill:#BD10E0,stroke:#fff,stroke-width:2px,color:#fff
    classDef subgraph_style fill:#D0021B,stroke:#fff,stroke-width:2px,color:#fff

    class Start,EpLoop start
    class End end
    class ComputeMu,ComputeL,ComputeMu2,ComputeU,ComputeLu,ComputeQ process
    class SyncCheck,Done,Converge decision
```

## Key Insight

NAF extends Q-learning to continuous actions by parameterizing Q(s,a) as a **quadratic form** in the action space:

```
Q(s,a) = V(s) + ½·uᵀ·P(s)·u    where u = a - μ(s), P(s) = L(s)ᵀ·L(s)
```

This ensures Q(s,a) is maximized at a = μ(s), so the greedy policy is simply μ(s) — no argmax needed. The lower-triangular L(s) ensures P(s) is positive semi-definite, guaranteeing the quadratic form has a unique maximum.
