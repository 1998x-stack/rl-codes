# DQN (Deep Q-Network)

## Paper Citation

Mnih, V. et al. (2015). "Human-level control through deep reinforcement learning." *Nature*, 518(7540), 529–533.

## Flowchart

```mermaid
graph TD
    Start((Start)) --> Init[Initialize replay buffer D with capacity N]
    Init --> InitQ[Initialize Q-network with random weights θ]
    InitQ --> InitTarget[Initialize target network with weights θ⁻ = θ]

    InitTarget --> EpLoop[For each episode]

    subgraph Episode Loop
        EpLoop --> Obs[Observe initial state s₁]
        Obs --> StepLoop[For each step t in episode]

        subgraph "Interaction Loop"
            StepLoop --> Epsilon{ε-greedy?}
            Epsilon -->|Random| ActRandom[Sample random action aₜ]
            Epsilon -->|Greedy| ActGreedy[aₜ = argmax_a Q(sₜ, a; θ)]
            ActRandom --> Exec
            ActGreedy --> Exec[Execute action aₜ]

            Exec --> Reward[Observe reward rₜ and next state sₜ₊₁]
            Reward --> Store[Store transition (sₜ, aₜ, rₜ, sₜ₊₁) in D]
            Store --> DoneStep{Episode done?}
            DoneStep -->|No| SampleFrom[Sample random minibatch of size M from D]

            subgraph "Q-Learning Update"
                SampleFrom --> Target["Compute target: yⱼ = rⱼ + γ·max_a' Q(s'ⱼ, a'; θ⁻)  if not terminal<br/>yⱼ = rⱼ  if terminal"]
                Target --> Loss["MSE Loss: L(θ) = E[(yⱼ - Q(sⱼ, aⱼ; θ))²]"]
                Loss --> UpdateQ["Gradient descent: θ ← θ - α·∇L(θ)"]
            end

            UpdateQ --> SyncCheck{Every C steps?}
            SyncCheck -->|Yes| SyncTarget[θ⁻ ← θ (copy weights)]
            SyncCheck -->|No| Continue
            SyncTarget --> Continue{Continue training?}
        end

        DoneStep -->|Yes| Continue{Continue training?}
        Continue -->|No| EpLoop
        Continue -->|Yes| NextEp{Next episode?}
        NextEp -->|Yes| EpLoop
        NextEp -->|No| End((End))
    end
```

## Key Insight

DQN stabilizes Q-learning with deep neural networks using two innovations: **(1) Experience Replay** — stores transitions and samples random minibatches to break temporal correlations, and **(2) Target Network** — a periodically-updated copy of the Q-network provides stable TD targets, preventing the moving-target problem that causes divergence.
