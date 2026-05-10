===========
Quick Start
===========

Training an Agent
=================

Programmatic API
----------------

::

   from rl_codes import AgentFactory
   import gymnasium as gym

   # Create factory and agent
   factory = AgentFactory()
   agent = factory.create("ppo", "CartPole-v1")

   # Training loop
   env = gym.make("CartPole-v1")
   state, _ = env.reset()

   for step in range(1000):
       action = agent.act(state)
       next_state, reward, terminated, truncated, _ = env.step(action)
       done = terminated or truncated

       if agent.update_frequency == "per_step":
           agent.store(state, action, reward, next_state, done)
           agent.update()
       else:
           agent.record_reward(state, action, reward, done)

       state = next_state
       if done: break

   env.close()

CLI Usage
---------

::

   # Basic training
   rl-train --algo ppo --env CartPole-v1 --episodes 1000

   # With custom hyperparameters
   rl-train --algo sac --env HalfCheetah-v4 --lr 1e-3 --episodes 500

   # View TensorBoard
   tensorboard --logdir logs/

Available Algorithms
====================

List all available algorithms::

   from rl_codes import AgentFactory
   print(AgentFactory.available())

Currently supports **23 algorithms**:

- **Value-Based**: DQN, Double DQN, Dueling DQN, C51, Rainbow, NAF
- **Policy Gradient**: REINFORCE, REINFORCE+Baseline, REINFORCE-C, Reparam PG, ACKTR
- **Actor-Critic**: A2C, A3C, Discrete PPO, Discrete SAC, SAC, SAC-v1, PPO, DDPG, TD3, TQC, GAIL, HER

Logging and Monitoring
======================

Every training run automatically produces:

- Console output with episode rewards
- Log files (loguru)
- CSV metrics for pandas analysis
- TensorBoard events for visualization
- Model checkpoints
