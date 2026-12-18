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
samples observations. A task or workflow that runs the step differently declares its own step as
:attr:`~isaaclab.envs.ManagerBasedRLEnvCfg.step_fn`, which the environment binds as ``step`` when it is
constructed. It writes the step from :meth:`~isaaclab.envs.ManagerBasedRLEnv.step_physics`, the managers, and
:meth:`~isaaclab.envs.ManagerBasedRLEnv.reset_envs` and :meth:`~isaaclab.envs.ManagerBasedRLEnv.observe`:

.. code-block:: python

    def my_step(env, action):
        env.step_physics(action)
        env.reset_buf = env.termination_manager.compute()
        env.reward_buf = env.reward_manager.compute(dt=env.step_dt)
        env_ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
        if len(env_ids) > 0:
            env.reset_envs(env_ids)
        return env.observe(), env.reward_buf, env.reset_terminated, env.reset_time_outs, env.extras

An environment with a custom step does not advertise ``autoreset_mode`` metadata, and only the default step
honors a visualizer's reset request.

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
