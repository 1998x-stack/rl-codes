================
Policy Gradient
================

Policy Gradient methods directly optimize the policy π(a|s) without a critic.

REINFORCE
=========

**Paper**: Williams (1992). "Simple Statistical Gradient-Following Algorithms." *Machine Learning*.

.. code-block:: python

   agent = AgentFactory().create("reinforce", "CartPole-v1")

Algorithm
---------

1. Run complete episode, collect (s,a,r)
2. Compute discounted returns: G_t = Σ γ^(k-t)·r_k
3. Loss: L = -Σ G_t·log π(a|s)
4. Gradient ascent on policy parameters

Key Properties
--------------

- Pure on-policy
- High variance
- Simple but effective

REINFORCE + Baseline
====================

Reduces variance by subtracting V(s) baseline::

   G'_t = G_t - V(s_t)

The baseline doesn't change the expected gradient but dramatically reduces variance.

ACKTR
=====

**Paper**: Wu et al. (2017). "Scalable Trust-Region Method using Kronecker-Factored Approximation." *NeurIPS*.

Natural Policy Gradient with K-FAC approximation for efficient trust-region updates.
