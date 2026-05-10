# Double DQN

## Paper Citation

van Hasselt, H., Guez, A., & Silver, D. (2016). "Deep Reinforcement Learning with Double Q-learning." *Proceedings of AAAI 2016*.

## Flowchart

```mermaid
graph TD
    Start((Start)) --> Init[Initialize replay buffer D with capacity N]
    Init --> InitQ1[Initialize Q₁-network with random weights θ₁]
    InitQ1 --> InitQ2[Initialize Q₂-network (target) with weights θ₂ = θ₁]
    InitQ2 --> InitC[Set target update frequency C]

    InitC --> EpLoop[For each episode]

    subgraph Episode Loop
        EpLoop --> Obs[Observe initial state s₁]
        Obs --> StepLoop[For each step t]

        subgraph "Interaction"
            StepLoop --> Epsilon{ε-greedy?}
            Epsilon -->|Random| ActRandom[aₜ = random action]
            Epsilon -->|Greedy| ActGreedy[aₜ = argmax_a Q₁(sₜ, a; θ₁)]
            ActRandom --> Exec
            ActGreedy --> Exec[Execute aₜ, observe rₜ, sₜ₊₁]
            Exec --> Store[Store (sₜ, aₜ, rₜ, sₜ₊₁) in D]
        end

        Store --> DoneCheck{Episode done?}
        DoneCheck -->|No| Learn
        DoneCheck -->|Yes| NextEp{Next episode?}
        NextEp -->|Yes| EpLoop
        NextEp -->|No| End((End))

        subgraph "Double DQN Update"
            Learn --> Sample[Sample minibatch from D]
            Sample --> SelectAction["Action selection using Q₁:<br/>a* = argmax_a' Q₁(s', a'; θ₁)"]
            SelectAction --> EvalTarget["Target evaluation using Q₂ (target net):<br/>y = r + γ · Q₂(s', a*; θ₂)"]
            EvalTarget --> Loss["MSE Loss: L(θ₁) = E[(y - Q₁(s, a; θ₁))²]"]
            Loss --> UpdateQ1["Gradient descent: θ₁ ← θ₁ - α·∇L(θ₁)"]
        end

        UpdateQ1 --> SyncCheck{Every C steps?}
        SyncCheck -->|Yes| SyncTarget[θ₂ ← θ₁]
        SyncCheck -->|No| LoopBack[Continue]
        SyncTarget --> LoopBack[Continue]
        LoopBack --> StepLoop
    end
```

## Key Insight

Double DQN addresses **overestimation bias** in standard DQN by decoupling action selection from value evaluation. In standard DQN, the same Q-network chooses the best action AND evaluates it, leading to systematic overestimation (max of noisy estimates). Double DQN uses Q₁ to **select** the best action (argmax) but Q₂ (the target network) to **evaluate** it, reducing overestimation and yielding more accurate value estimates.
