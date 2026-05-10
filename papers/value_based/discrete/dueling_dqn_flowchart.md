# Dueling DQN

## Paper Citation

Wang, Z. et al. (2016). "Dueling Network Architectures for Deep Reinforcement Learning." *Proceedings of ICML 2016*.

## Flowchart

```mermaid
graph TD
    Start((Start)) --> Init[Initialize replay buffer D]
    Init --> InitNet[Initialize dueling Q-network with weights θ]
    InitNet --> InitTarget[Initialize target network θ⁻ = θ]
    InitTarget --> EpLoop[For each episode]

    subgraph Episode Loop
        EpLoop --> Obs[Observe state s]
        Obs --> Epsilon{ε-greedy?}
        Epsilon -->|Random| ActRandom[a = random action]
        Epsilon -->|Greedy| ActGreedy[Compute Q via dueling architecture]

        ActGreedy --> DuelEval

        subgraph "Dueling Architecture: Q(s, a; θ)"
            DuelEval --> Backbone[Shared feature extractor:<br/>h = φ(s; θ)]
            Backbone --> ValueStream["Value stream V(s; θ_V):<br/>scalar state value"]
            Backbone --> AdvStream["Advantage stream A(s, a; θ_A):<br/>|A|-dim action advantage"]
            ValueStream --> Combine["Combine:<br/>Q(s, a) = V(s) + A(s, a) - (1/|A|)·Σ_a' A(s, a')"]
            AdvStream --> Combine
        end

        Combine --> GetMaxQ["a = argmax_a Q(s, a)"]
        ActRandom --> Exec
        GetMaxQ --> Exec[Execute action a]
        Exec --> Reward[Observe reward r, next state s']
        Reward --> Store[Store (s, a, r, s') in D]

        DoneCheck{Episode done?} -->|No| Learn
        DoneCheck -->|Yes| NextEp{Continue?}
        NextEp -->|Yes| EpLoop
        NextEp -->|No| End((End))

        subgraph "Dueling Update"
            Learn --> Sample[Sample minibatch from D]
            Sample --> DuelTarget["Compute target per dueling formula:<br/>y = r + γ·max_a' Q(s', a'; θ⁻)"]
            DuelTarget --> DuelLoss["Loss: L(θ) = E[(y - Q(s, a; θ))²]"]
            DuelLoss --> DuelUpdate["Gradient descent: θ ← θ - α·∇L(θ)<br/>Gradients flow through both V and A streams"]
        end

        DuelUpdate --> SyncCheck{Every C steps?}
        SyncCheck -->|Yes| Sync[θ⁻ ← θ]
        SyncCheck -->|No| Continue
        Sync --> Continue[Continue]
        Continue --> StepLoop[Next step]
        StepLoop --> Obs
    end
```

## Key Insight

Dueling DQN splits the Q-network into two parallel heads: a **value stream** V(s) that estimates how good a state is regardless of action, and an **advantage stream** A(s, a) that estimates how much better each action is compared to average. By subtracting the mean advantage, the identity of Q is preserved. This allows the network to learn which states are valuable without learning the Q-value for every action — especially useful when the choice of action has minimal impact on the environment.
