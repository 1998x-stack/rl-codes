====================
Comparing Algorithms
====================

This tutorial shows you how to systematically compare RL algorithms on the same environment.

Why Compare Algorithms?
========================

Different algorithms excel in different scenarios:

- **Value-based** methods (DQN, Rainbow) are sample-efficient for discrete actions
- **Actor-Critic** methods (PPO, SAC) handle continuous control better
- **On-policy** methods (PPO, A2C) are simpler but need more samples
- **Off-policy** methods (SAC, TD3) reuse data more efficiently

Setting Up the Comparison
==========================

Let's compare 4 algorithms on CartPole-v1:

.. code-block:: python

   from rl_codes import AgentFactory
   import gymnasium as gym
   import numpy as np
   import matplotlib.pyplot as plt

   algorithms = ["dqn", "reinforce", "a2c", "reinforce_baseline"]
   env_name = "CartPole-v1"
   episodes = 200

   results = {}

   factory = AgentFactory()

   for algo in algorithms:
       agent = factory.create(algo, env_name)
       env = gym.make(env_name)
       rewards = []

       for ep in range(episodes):
           state, _ = env.reset()
           agent.reset()
           ep_reward = 0

           for step in range(500):
               action = agent.act(state)
               ns, r, t, tr, _ = env.step(action)
               done = t or tr

               if agent.update_frequency == "per_step":
                   agent.store(state, action, r, ns, done)
                   agent.update()
               else:
                   agent.record_reward(state, action, r, done)

               state = ns
               ep_reward += r
               if done: break

           rewards.append(ep_reward)

       results[algo] = rewards
       env.close()
       print(f"{algo}: avg={np.mean(rewards[-50:]):.1f}, best={max(rewards)}")

Visualizing Results
====================

.. code-block:: python

   plt.figure(figsize=(12, 6))

   for algo, rewards in results.items():
       # 50-episode moving average
       ma = np.convolve(rewards, np.ones(50)/50, mode='valid')
       plt.plot(ma, label=algo)

   plt.xlabel('Episode')
   plt.ylabel('Average Reward (50-ep MA)')
   plt.title(f'Algorithm Comparison on {env_name}')
   plt.legend()
   plt.grid(True, alpha=0.3)
   plt.savefig('comparison.png', dpi=150, bbox_inches='tight')
   plt.show()

Expected Results on CartPole-v1
================================

.. list-table::
   :header-rows: 1
   :widths: 25 20 20 20 15

   * - Algorithm
     - Best Reward
     - Avg (last 50)
     - Time (200 ep)
     - Notes
   * - DQN
     - 31
     - 10
     - ~46s
     - Needs more episodes
   * - REINFORCE
     - 500
     - 190
     - ~70s
     - High variance
   * - REINFORCE+Baseline
     - 500
     - 301
     - ~153s
     - Best avg, lower variance
   * - A2C
     - 81
     - 22
     - ~24s
     - Fastest convergence

Using the Experiment Runner
============================

For systematic benchmarking, use the built-in experiment framework:

::

   # Run multiple experiments
   python experiments/scripts/run_experiment.py --algo dqn --env CartPole-v1 --episodes 200
   python experiments/scripts/run_experiment.py --algo reinforce --env CartPole-v1 --episodes 200
   python experiments/scripts/run_experiment.py --algo a2c --env CartPole-v1 --episodes 200

Each experiment produces:

- ``summary.json`` — Structured results
- ``metrics.csv`` — Episode-level data
- ``experiment.log`` — Full log output
- ``tensorboard/`` — TensorBoard events

Comparing on Continuous Environments
=====================================

For continuous control (e.g., Pendulum-v1), compare:

.. code-block:: python

   continuous_algos = ["ppo", "sac", "ddpg", "td3"]

   for algo in continuous_algos:
       agent = AgentFactory().create(algo, "Pendulum-v1")
       # ... same training loop

Key Takeaways
=============

1. **No single best algorithm** — the best choice depends on your environment
2. **Start simple** — try DQN for discrete, PPO for continuous
3. **Use off-policy** when sample efficiency matters (SAC, TD3)
4. **Use on-policy** when stability matters (PPO, A2C)

Next Steps
==========

- :doc:`/algorithms/value_based` — Deep dive into value-based methods
- :doc:`/algorithms/actor_critic` — Actor-Critic algorithms
- :doc:`custom_environment` — Train on your own environment
