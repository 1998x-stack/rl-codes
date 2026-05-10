========
RL Codes
========

.. image:: https://img.shields.io/badge/python-3.10%2B-blue
   :target: https://www.python.org/

.. image:: https://img.shields.io/badge/algorithms-23-orange
   :target: https://github.com/1998x-stack/rl-codes

**23 Reinforcement Learning algorithms implemented in PyTorch.**

RL Codes provides a **factory-pattern** collection of RL algorithms with unified
interfaces, configurable environments, and production-ready tooling.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart
   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/your_first_agent
   tutorials/comparing_algorithms
   tutorials/custom_environment
   tutorials/logging_monitoring

.. toctree::
   :maxdepth: 2
   :caption: Algorithms

   algorithms/index
   algorithms/value_based
   algorithms/policy_gradient
   algorithms/actor_critic

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index
   api/factory
   api/agent
   api/buffer
   api/logger
   api/networks
   api/env_manager

.. toctree::
   :maxdepth: 1
   :caption: Project

   changelog
   contributing
   license

Installation
============

Install from PyPI::

   pip install rl-codes

Or from source::

   git clone https://github.com/1998x-stack/rl-codes
   cd rl-codes
   pip install -e .

Quick Start
===========

Train PPO on CartPole in 3 lines of code:

.. code-block:: python

   from rl_codes import AgentFactory

   factory = AgentFactory()
   agent = factory.create("ppo", "CartPole-v1")

Or use the CLI::

   rl-train --algo ppo --env CartPole-v1 --episodes 1000

Algorithm Matrix
================

+------------------+---------------------------------------+--------------------------+
| Strategy         | Discrete                              | Continuous               |
+==================+=======================================+==========================+
| Value-Based      | DQN · Double DQN · Dueling DQN · C51  | NAF                      |
|                  | · Rainbow                             |                          |
+------------------+---------------------------------------+--------------------------+
| Policy Gradient  | REINFORCE · REINFORCE+Baseline · ACKTR| REINFORCE-C · Reparam PG |
+------------------+---------------------------------------+--------------------------+
| Actor-Critic     | A2C · A3C · Discrete PPO · Discrete   | SAC · SAC-v1 · PPO ·     |
|                  | SAC                                   | DDPG · TD3 · TQC · GAIL  |
|                  |                                       | · HER                    |
+------------------+---------------------------------------+--------------------------+

All **23 algorithms** are verified to run on their target environments.

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
