# PPO — Proximal Policy Optimization (Continuous)

> **Paper:** Schulman et al. 2017, *"Proximal Policy Optimization Algorithms"*
>
> **Key Insight:** PPO restricts policy updates via a clipped probability ratio, preventing destructive large steps while reusing data for multiple epochs — striking the best practical balance between sample efficiency and stability.

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Actor π<sub>θ</sub>\nGaussian + tanh squashing"]
        A2["Initialize Critic V<sub>φ</sub>"]
    end

    subgraph ROLLOUT["🎲 Data Collection (per episode)"]
        B1["Reset environment → s₀"]
        B2["For t = 0 to T:"]
        B3["Sample a<sub>t</sub> ~ π<sub>θ</sub>(·|s<sub>t</sub>)\nGaussian(μ, σ) → tanh squashing"]
        B4["Execute a<sub>t</sub>, observe r<sub>t</sub>, s<sub>t+1</sub>"]
        B5["Store (s<sub>t</sub>, a<sub>t</sub>, r<sub>t</sub>, s<sub>t+1</sub>)"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph GAE["📐 Advantage Estimation"]
        C1["Compute TD residuals:\nδ<sub>t</sub> = r<sub>t</sub> + γV(s<sub>t+1</sub>) − V(s<sub>t</sub>)"]
        C2["Compute GAE:\nÂ<sub>t</sub> = Σ (γλ)<sup>k</sup> δ<sub>t+k</sub>"]
        C1 --> C2
    end

    subgraph PPO_UPDATE["🔄 PPO-Clip Update (K epochs)"]
        D1["Compute importance ratio:\nr<sub>t</sub>(θ) = π<sub>θ</sub>(a<sub>t</sub>|s<sub>t</sub>) / π<sub>θ_old</sub>(a<sub>t</sub>|s<sub>t</sub>)"]
        D2["Clipped surrogate objective:\nL<sup>CLIP</sup> = E[min(r<sub>t</sub>Â<sub>t</sub>,\nclip(r<sub>t</sub>, 1−ε, 1+ε)Â<sub>t</sub>)]"]
        D3["Critic loss:\nL<sup>VF</sup> = (V<sub>φ</sub>(s<sub>t</sub>) − R<sub>t</sub>)²"]
        D4["Entropy bonus: S[π<sub>θ</sub>]\n(encourages exploration)"]
        D5["Total loss:\nL = L<sup>CLIP</sup> − c₁L<sup>VF</sup> + c₂S"]
        D6["Gradient step on θ, φ"]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6
    end

    subgraph LOOP["🔁 Loop Control"]
        E1["Repeat K epochs\n(ε = 0.1~0.3)"]
        E2["Update θ_old ← θ"]
        E3["Next episode?"]
    end

    INIT --> ROLLOUT
    ROLLOUT --> GAE
    GAE --> D1
    D6 --> E1
    E1 --> E2
    E2 --> E3
    E3 -->|Yes| B1
    E3 -->|No| F1["✅ Final Policy π<sub>θ*</sub>"]

    style INIT fill:#e8f5e9
    style ROLLOUT fill:#e3f2fd
    style GAE fill:#fff3e0
    style PPO_UPDATE fill:#fce4ec
    style LOOP fill:#f3e5f5
```

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| Clip range ε | 0.1 – 0.3 | Max policy change per update |
| GAE λ | 0.95 | Bias-variance tradeoff |
| Discount γ | 0.99 | Future reward weighting |
| Epochs K | 3 – 10 | Data reuse per batch |
| Batch size | 64 – 4096 | Minibatch SGD size |
