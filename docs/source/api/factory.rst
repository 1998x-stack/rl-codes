=============
AgentFactory
=============

.. autoclass:: rl_codes.core.factory.AgentFactory
   :members:
   :undoc-members:
   :show-inheritance:

Usage Examples
==============

Basic usage:

.. code-block:: python

   from rl_codes import AgentFactory

   factory = AgentFactory()
   agent = factory.create("ppo", "CartPole-v1")

Override hyperparameters:

.. code-block:: python

   agent = factory.create(
       "sac",
       "HalfCheetah-v4",
       learning_rate=1e-3,
       hidden_sizes=[512, 512],
   )

Register custom algorithms:

.. code-block:: python

   from rl_codes.core.factory import AgentFactory

   AgentFactory.register(
       "my_custom_algo",
       "my_module",
       "MyCustomAgent",
   )
