=================
Your First Agent
=================

This tutorial walks you through training your first RL agent in under 5 minutes.

Prerequisites
=============

Make sure you have rl-codes installed::

   pip install rl-codes

Step 1: Choose an Algorithm and Environment
============================================

Let's start with **DQN** on **CartPole-v1**, one of the simplest RL setups:

.. code-block:: python

   from rl_codes import AgentFactory

   factory = AgentFactory()
   agent = factory.create("dqn", "CartPole-v1")

That's it! The factory automatically:

- Inspects the environment's observation and action spaces
- Configures the network architecture
- Sets default hyperparameters
- Returns a ready-to-train agent

Step 2: Run the Training Loop
==============================

Every agent follows a simple interface:

- ``agent.act(state)`` → returns an action
- ``agent.store(...)`` → stores a transition (for off-policy algorithms)
- ``agent.record_reward(...)`` → records a reward (for on-policy algorithms)
- ``agent.update()`` → performs a gradient update
- ``agent.reset()`` → resets internal buffers (call at episode start)

Here's the full training loop:

.. code-block:: python

   import gymnasium as gym

   env = gym.make("CartPole-v1")
   state, _ = env.reset()
   agent.reset()

   for episode in range(500):
       episode_reward = 0

       for step in range(500):
           action = agent.act(state)
           next_state, reward, terminated, truncated, _ = env.step(action)
           done = terminated or truncated

           # Store and update (off-policy)
           if agent.update_frequency == "per_step":
               agent.store(state, action, reward, next_state, done)
               agent.update()
           else:
               agent.record_reward(state, action, reward, done)

           state = next_state
           episode_reward += reward

           if done:
               break

       print(f"Episode {episode}: reward={episode_reward}")

   env.close()

Step 3: Use the CLI (Even Easier!)
===================================

You don't even need to write code. Use the built-in CLI:

::

   rl-train --algo dqn --env CartPole-v1 --episodes 500

This automatically:

- Creates the agent and environment
- Runs training
- Logs metrics to console, CSV, and TensorBoard
- Saves the best model checkpoint

Step 4: Monitor with TensorBoard
=================================

After training, visualize the results:

::

   tensorboard --logdir logs/dqn/CartPole-v1/tensorboard/

You'll see:

- **reward/episode**: Raw episode reward
- **reward/ma_100**: 100-episode moving average
- **reward/best**: Best reward so far
- **loss/train**: Training loss
- **episode/length**: Episode length

.. image:: _static/tensorboard_example.png
   :alt: TensorBoard dashboard
   :align: center

Step 5: Save and Load Models
==============================

Save the trained model:

.. code-block:: python

   agent.save("dqn_cartpole.pth")

Load it later:

.. code-block:: python

   agent.load("dqn_cartpole.pth")

Evaluate the trained agent:

.. code-block:: python

   env = gym.make("CartPole-v1", render_mode="human")
   state, _ = env.reset()
   for _ in range(1000):
       action = agent.act(state, deterministic=True)
       state, _, terminated, truncated, _ = env.step(action)
       if terminated or truncated: break
   env.close()

Next Steps
==========

- :doc:`comparing_algorithms` — Compare different algorithms
- :doc:`custom_environment` — Train on custom environments
- :doc:`logging_monitoring` — Advanced logging and monitoring
- :doc:`/algorithms/index` — Browse all 23 algorithms
