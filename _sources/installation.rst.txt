============
Installation
============

Requirements
============

- Python 3.10+
- PyTorch 2.0+

Install from PyPI
=================

::

   pip install rl-codes

With optional dependencies
==========================

::

   # Atari environments
   pip install rl-codes[atari]

   # Box2D environments
   pip install rl-codes[box2d]

   # MuJoCo environments
   pip install rl-codes[mujoco]

   # Development dependencies
   pip install rl-codes[dev]

   # All dependencies
   pip install rl-codes[all]

Install from Source
===================

::

   git clone https://github.com/1998x-stack/rl-codes
   cd rl-codes
   pip install -e .

Verify Installation
===================

::

   python -c "
   from rl_codes import AgentFactory
   f = AgentFactory()
   print(f'OK: {len(f.available())} algorithms')
   "

CLI Tool
========

After installation, the ``rl-train`` command is available::

   rl-train --algo dqn --env CartPole-v1 --episodes 500
