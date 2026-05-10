=============
Actor-Critic
=============

Actor-Critic methods jointly learn a policy (Actor) and a value function (Critic).

PPO (Proximal Policy Optimization)
==================================

**Paper**: Schulman et al. (2017). "Proximal Policy Optimization Algorithms." *arXiv*.

.. code-block:: python

   agent = AgentFactory().create("ppo", "HalfCheetah-v4")

Key Features
------------

- Clipped surrogate loss prevents destructive updates
- GAE for advantage estimation
- Multiple epochs per rollout
- Supports both discrete and continuous actions

Loss Function
-------------

::

   L(θ) = min(r(θ)·A, clip(r(θ), 1-ε, 1+ε)·A)

where r(θ) = π_new/π_old is the probability ratio.

SAC (Soft Actor-Critic)
=======================

**Paper**: Haarnoja et al. (2018). "Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL." *ICML*.

.. code-block:: python

   agent = AgentFactory().create("sac", "Humanoid-v5")

Maximizes expected return plus entropy::

   J(π) = E[Σ r + α·H(π)]

Key Features
------------

- Off-policy, sample efficient
- Automatic temperature tuning (α)
- Dual critics with min-Q
- Tanh squashing for continuous actions

TD3 (Twin Delayed DDPG)
=======================

**Paper**: Fujimoto et al. (2018). "Addressing Function Approximation Error in Actor-Critic Methods." *ICML*.

Three improvements over DDPG:

1. **Twin Critics**: Q₁, Q₂ → take min to reduce overestimation
2. **Delayed Updates**: Update actor every 2 critic steps
3. **Target Smoothing**: Add clipped noise to target actions

DDPG
====

**Paper**: Lillicrap et al. (2016). "Continuous Control with Deep RL." *ICLR*.

Deterministic policy gradient with:
- Actor μ(s) → action
- Critic Q(s,a) → value
- OU noise for exploration
- Target networks for stability

Other Algorithms
================

- **A2C**: Synchronous Advantage Actor-Critic
- **A3C**: Asynchronous A3C (multi-worker)
- **TQC**: Truncated Quantile Critics (SAC++ with N critics)
- **GAIL**: Generative Adversarial Imitation Learning
- **HER**: Hindsight Experience Replay
