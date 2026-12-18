isaaclab.envs
=============

.. automodule:: isaaclab.envs

  .. rubric:: Submodules

  .. autosummary::

    mdp
    reset

  .. rubric:: Classes

  .. autosummary::

    ManagerBasedEnv
    ManagerBasedEnvCfg
    ManagerBasedRLEnv
    ManagerBasedRLEnvCfg
    DirectRLEnv
    DirectRLEnvCfg
    DirectMARLEnv
    DirectMARLEnvCfg
    ManagerBasedRLMimicEnv
    MimicEnvCfg
    SubTaskConfig
    SubTaskConstraintConfig
    ViewerCfg

Manager Based Environment
-------------------------

.. autoclass:: ManagerBasedEnv
    :members:

.. autoclass:: ManagerBasedEnvCfg
    :members:
    :exclude-members: __init__, class_type

Manager Based RL Environment
----------------------------

Episode resets
~~~~~~~~~~~~~~

By default, ``step`` resets terminated, truncated, and visualizer-requested environments before it
samples observations. It is written out with the environment's step methods:

.. code-block:: python

    def step(self, action):
        self.step_physics(action)
        terminated, truncated = self.compute_dones_and_rewards()
        env_ids, truncated = self.env_ids_to_reset(truncated)
        if len(env_ids) > 0:
            self.reset_envs(env_ids)
        return self.observe(), self.reward_buf, terminated, truncated, self.extras

A task or workflow that runs the step differently writes its own step with the same methods and declares it as
:attr:`~isaaclab.envs.ManagerBasedRLEnvCfg.step_fn`, which the environment binds as ``step`` when it is
constructed. An environment with a custom step does not advertise ``autoreset_mode`` metadata.

* Recording workflows declare :func:`~isaaclab.envs.mdp.recorders.recording_step`, which leaves ended episodes
  unreset so the workflow can capture and export them, then reset them. The :ref:`recorder-capture` example shows
  the sequence.
* RL rollouts that bootstrap from terminal observations declare a step that stores the observations of the ended
  episodes in ``extras["final_obs"]`` before resetting them. The RL entry points declare
  :func:`~isaaclab_rl.entrypoints.common.rollout_step` unless the task declares its own step, which then owns its
  terminal observations.
* LEAPP export declares its own step: annotation runs on the first action application, while subsequent physics
  substeps read fresh state. Training-only terms are omitted in configuration.

Dataset recording is explicit. Environments do not construct a recorder manager or dispatch
capture callbacks during step, reset, reset_to, or close. Recording workflows own their episode
storage, initial-state capture after reset, success classification, export, and file closure.
See :ref:`recorder-capture` for the dataset API and migration.

.. autoclass:: ManagerBasedRLEnv
    :members:
    :inherited-members:
    :show-inheritance:

.. autoclass:: ManagerBasedRLEnvCfg
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

Direct RL Environment
---------------------

.. autoclass:: DirectRLEnv
    :members:
    :inherited-members:
    :show-inheritance:

.. autoclass:: DirectRLEnvCfg
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

Direct Multi-Agent RL Environment
---------------------------------

.. autoclass:: DirectMARLEnv
    :members:
    :inherited-members:
    :show-inheritance:

.. autoclass:: DirectMARLEnvCfg
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

Mimic Environment
-----------------

.. autoclass:: ManagerBasedRLMimicEnv
    :members:
    :inherited-members:
    :show-inheritance:

.. autoclass:: MimicEnvCfg
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

.. autoclass:: SubTaskConfig
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

.. autoclass:: SubTaskConstraintConfig
    :members:
    :inherited-members:
    :show-inheritance:
    :exclude-members: __init__, class_type

Common
------

.. autoclass:: ViewerCfg
    :members:
    :exclude-members: __init__

Additional Public Classes
-------------------------

The following classes are part of the public :mod:`isaaclab.envs` API.

.. currentmodule:: isaaclab.envs

.. autosummary::
   :nosignatures:

   DataGenConfig
   SubTaskConstraintCoordinationScheme
   SubTaskConstraintType
   VideoRecorderCfg

.. autoclass:: DataGenConfig
   :show-inheritance:

.. autoclass:: SubTaskConstraintCoordinationScheme
   :show-inheritance:

.. autoclass:: SubTaskConstraintType
   :show-inheritance:

.. autoclass:: VideoRecorderCfg
   :members:
   :show-inheritance:
   :exclude-members: __init__

.. toctree::
   :hidden:

   isaaclab.envs.leapp_deployment_env
