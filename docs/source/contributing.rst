============
Contributing
============

Development Setup
==================

::

   git clone https://github.com/1998x-stack/rl-codes
   cd rl-codes
   pip install -e ".[dev]"

Running Tests
==============

::

   pytest tests/ -v

Code Style
==========

We use:

- **black** for formatting: ``black rl_codes/``
- **ruff** for linting: ``ruff check rl_codes/``

Adding a New Algorithm
=======================

1. Create ``rl_codes/algorithms/my_algo.py``
2. Inherit from ``BaseAgent``
3. Implement: ``act()``, ``store()/record_reward()``, ``update()``, ``save()``, ``load()``
4. Register in ``rl_codes/core/factory.py``
5. Add tests in ``tests/``
6. Document in ``docs/source/algorithms/``

Pull Request Process
=====================

1. Fork the repository
2. Create a feature branch
3. Write tests for new features
4. Ensure all tests pass
5. Submit a pull request
