=======================
Logging and Monitoring
=======================

This tutorial covers the comprehensive logging system built into rl-codes.

Automatic Logging
==================

Every training run with ``rl-train`` or ``TrainingLogger`` automatically produces:

1. **Console output** — Real-time episode metrics
2. **Log file** — Structured loguru logs with rotation
3. **CSV file** — Episode-level metrics for analysis
4. **TensorBoard events** — Interactive visualization
5. **Model checkpoints** — Best model auto-saved

Console Output
==============

During training, you'll see::

   Episode    10 | Reward:    150.0 | Avg(100):   120.5 | Best:   200.0 | Steps: 150
   Episode    20 | Reward:    180.0 | Avg(100):   135.2 | Best:   200.0 | Steps: 180
   Episode    30 | Reward:    200.0 | Avg(100):   145.8 | Best:   200.0 | Steps: 200

Each line includes:

- Current episode reward
- Moving average (configurable window)
- Best reward so far
- Episode length

CSV Metrics
============

The CSV file at ``logs/{algo}/{env}/metrics.csv`` contains:

.. code-block:: csv

   episode,reward,steps,loss,mean_100,mean_500,best,steps_per_sec
   1,11.0,11,0.0,11.0,11.0,11.0,1678.9
   2,15.0,15,0.5,13.0,13.0,15.0,850.2
   ...

Load and analyze with pandas:

.. code-block:: python

   import pandas as pd
   import matplotlib.pyplot as plt

   df = pd.read_csv("logs/dqn/CartPole-v1/metrics.csv")

   # Plot training curve
   df.plot(x="episode", y="reward", figsize=(10, 6))
   plt.title("DQN Training on CartPole-v1")
   plt.ylabel("Episode Reward")
   plt.savefig("training_curve.png", dpi=150)

TensorBoard Dashboard
======================

Launch TensorBoard:

::

   tensorboard --logdir logs/

Available scalar metrics:

- ``reward/episode`` — Raw episode reward
- ``reward/ma_100`` — 100-episode moving average
- ``reward/ma_10`` — 10-episode moving average
- ``reward/best`` — Best reward achieved
- ``loss/train`` — Training loss (algorithm-specific)
- ``episode/length`` — Episode length
- ``episode/steps_per_sec`` — Training throughput
- ``misc/epsilon`` — Exploration rate (DQN, etc.)
- ``misc/alpha`` — Temperature (SAC, etc.)
- ``misc/entropy`` — Policy entropy

Custom Logging
===============

For advanced use cases, configure the logger:

.. code-block:: python

   from rl_codes.core.logger import TrainingLogger

   logger = TrainingLogger(
       algorithm="custom_algo",
       env_name="MyEnv-v0",
       log_dir="./my_logs",
       tb_dir="./my_tensorboard",
   )

   # Log custom metrics
   logger.log_episode(
       episode=1,
       reward=100.0,
       steps=50,
       loss=0.5,
       extra={
           "my_custom_metric": 42.0,
           "exploration_rate": 0.1,
       },
   )

   # Log errors
   logger.log_error(1, ValueError("Something went wrong"))

   # Log checkpoints
   logger.log_checkpoint(1, "model_v1.pth")

   logger.close()

Error Handling
===============

Errors are automatically logged:

.. code-block:: python

   try:
       # Training code
       pass
   except Exception as e:
       logger.log_error(episode, e)
       raise

The error is recorded in:

- Log file (with full traceback)
- TensorBoard (as text event)
- summary.json (for experiment runner)

Analyzing Multiple Runs
=========================

Compare multiple training runs:

.. code-block:: python

   import pandas as pd
   import matplotlib.pyplot as plt
   from pathlib import Path

   log_dir = Path("logs")
   fig, ax = plt.subplots(figsize=(12, 6))

   for csv_file in log_dir.rglob("*/metrics.csv"):
       algo = csv_file.parent.parent.name
       env = csv_file.parent.name
       df = pd.read_csv(csv_file)
       ax.plot(df["episode"], df["reward"], label=f"{algo}/{env}", alpha=0.7)

   ax.set_xlabel("Episode")
   ax.set_ylabel("Reward")
   ax.legend()
   ax.grid(True, alpha=0.3)
   plt.savefig("all_runs.png", dpi=150)

Next Steps
==========

- :doc:`/api/logger` — TrainingLogger API reference
- :doc:`comparing_algorithms` — Systematic algorithm comparison
- :doc:`/algorithms/index` — Browse all algorithms
