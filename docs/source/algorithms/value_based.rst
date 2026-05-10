=============
Value-Based
=============

Value-Based methods learn the Q-value function Q(s,a) and derive the policy
implicitly through argmax.

DQN (Deep Q-Network)
====================

**Paper**: Mnih et al. (2015). "Human-level control through deep reinforcement learning." *Nature*.

.. code-block:: python

   from rl_codes import AgentFactory
   agent = AgentFactory().create("dqn", "CartPole-v1")

Key Features
------------

- Experience replay buffer
- Target network for stability
- ε-greedy exploration
- MSE loss on Q-values

Algorithm Flow
--------------

1. Initialize replay buffer D and Q-networks
2. For each episode:
   - Observe state s
   - Select action via ε-greedy
   - Execute action, observe (r, s')
   - Store transition in D
   - Sample minibatch from D
   - Compute target: y = r + γ·max Q(s', a')
   - Update Q-network with gradient descent
   - Periodically copy weights to target network

Hyperparameters
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 30

   * - Parameter
     - Default
   * - learning_rate
     - 1e-3
   * - gamma
     - 0.99
   * - batch_size
     - 32
   * - buffer_size
     - 10000
   * - epsilon_start
     - 1.0
   * - epsilon_min
     - 0.1
   * - epsilon_decay
     - 0.995

Double DQN
==========

**Paper**: van Hasselt et al. (2016). "Deep Reinforcement Learning with Double Q-learning." *AAAI*.

Decouples action selection from evaluation to reduce overestimation bias::

   target: y = r + γ·Q₂(s', argmax Q₁(s', a'))

Dueling DQN
===========

**Paper**: Wang et al. (2016). "Dueling Network Architectures for Deep Reinforcement Learning." *ICML*.

Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))

C51 (Categorical DQN)
=====================

**Paper**: Bellemare et al. (2017). "A Distributional Perspective on Reinforcement Learning." *ICML*.

Learns probability distribution over Q values using N=51 atoms.

Rainbow
=======

**Paper**: Hessel et al. (2018). "Rainbow: Combining Improvements in Deep Reinforcement Learning." *AAAI*.

Combines all 6 DQN improvements:

1. Double DQN
2. Dueling Architecture
3. Prioritized Experience Replay
4. Multi-step returns
5. Noisy Networks
6. Distributional RL (C51)
