# GAIL — Generative Adversarial Imitation Learning

> **Paper:** Ho & Ermon 2016, *"Generative Adversarial Imitation Learning"*
>
> **Key Insight:** Frames imitation learning as a **GAN game** — the Generator (policy) tries to produce trajectories indistinguishable from expert demonstrations, while the Discriminator learns to tell them apart. The discriminator's output becomes the reward signal.

## Adversarial Framework

```
┌─────────────────────────────────────────────────────────┐
│                    THE GAN GAME                         │
│                                                         │
│  🎭 Generator (Policy π)        🕵️ Discriminator D      │
│  Goal: Fool D into thinking     Goal: Correctly classify │
│  fake trajectories are real     expert vs fake traj       │
│  ← ← ← ← ← ← ← ← ← ← ← ← ← ← → → → → → → → → → → → → → │
│                                                         │
│  Reward for π = −log(1 − D(s,a))                       │
│  Loss for D = −E[log D(expert)] − E[log(1−D(fake))]    │
└─────────────────────────────────────────────────────────┘
```

## Workflow

```mermaid
graph TD
    subgraph INIT["🔧 Initialization"]
        A1["Initialize Generator/Actor π<sub>θ</sub>"]
        A2["Initialize Discriminator D<sub>w</sub>"]
        A3["Load Expert Dataset 𝒟<sub>E</sub>\n{(s<sub>e</sub>, a<sub>e</sub>, s'<sub>e</sub>)}"]
        A4["Initialize Critic V<sub>φ</sub>\n(for GAE/TRPO/PPO updates)"]
    end

    subgraph GEN_COLLECT["🎭 Generator: Collect Trajectories"]
        B1["Reset environment → s₀"]
        B2["For t = 0 to T:"]
        B3["Sample a<sub>t</sub> ~ π<sub>θ</sub>(·|s<sub>t</sub>)"]
        B4["Execute a<sub>t</sub>, observe s<sub>t+1</sub>"]
        B5["Get adversarial reward:\nr<sub>adv</sub> = −log(1 − D<sub>w</sub>(s<sub>t</sub>, a<sub>t</sub>))"]
        B6["Store (s<sub>t</sub>, a<sub>t</sub>, r<sub>adv</sub>, s<sub>t+1</sub>)"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6
    end

    subgraph GEN_UPDATE["📈 Generator (Policy) Update"]
        C1["Compute advantages using\nGAE with adversarial rewards"]
        C2["Update π<sub>θ</sub> via PPO/TRPO:\nmaximize E[r<sub>adv</sub>]\n(i.e., fool the discriminator)"]
        C1 --> C2
    end

    subgraph DISC_UPDATE["🕵️ Discriminator Update"]
        D1["Sample expert batch from 𝒟<sub>E</sub>"]
        D2["Sample generated batch from\nGenerator trajectories"]
        D3["Compute D loss:\nL<sub>D</sub> = −E<sub>E</sub>[log D(s,a)]\n     − E<sub>G</sub>[log(1 − D(s,a))]"]
        D4["L2 regularization on D weights:\n+ λ‖w‖²"]
        D5["Gradient descent on w"]
        D1 --> D3
        D2 --> D3
        D3 --> D4 --> D5
    end

    subgraph LOOP["🔁 Adversarial Loop"]
        E1["Alternate:\n1 Generator update step\n1 Discriminator update step\n(for N iterations)"]
    end

    INIT --> GEN_COLLECT
    GEN_COLLECT --> C1
    C2 --> D1
    C2 --> D2
    D5 --> E1
    E1 -->|Not converged| GEN_COLLECT
    E1 -->|Converged| F1["✅ Policy π<sub>θ*</sub> ≈ π<sub>expert</sub>"]

    style INIT fill:#e8f5e9
    style GEN_COLLECT fill:#e3f2fd
    style GEN_UPDATE fill:#fce4ec
    style DISC_UPDATE fill:#fff3e0
    style LOOP fill:#f3e5f5
```

## Discriminator as Reward Function

The discriminator learns:

$$D_w(s, a) = \sigma(\text{logit}_w(s, a)) = P(\text{expert} \mid s, a)$$

The reward for the policy is:

$$r(s, a) = -\log(1 - D_w(s, a))$$

- When D thinks trajectory is **expert** → D ≈ 1 → r ≈ ∞ (large reward)
- When D thinks trajectory is **fake** → D ≈ 0 → r ≈ 0 (no reward)

## Key Parameters

| Hyperparameter | Typical Value | Role |
|---|---|---|
| Expert trajectories | 10–100 | Size of 𝒟<sub>E</sub> |
| D hidden layers | 2×100 | Discriminator capacity |
| D update steps | 1 per iter | Discriminator training steps |
| GAE λ | 0.95 | Advantage estimation |
| KL penalty (TRPO) | 0.01 | Trust region constraint |
| L2 reg λ | 0.001 | Discriminator regularization |
| Discount γ | 0.99 | Future reward weighting |
