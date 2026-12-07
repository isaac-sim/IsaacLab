isaaclab.envs
=============

.. automodule:: isaaclab.envs

  .. rubric:: Submodules

  .. autosummary::

    mdp
    reset
    ui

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

Custom step functions
~~~~~~~~~~~~~~~~~~~~~

Set :attr:`ManagerBasedRLEnvCfg.step_fn` before constructing the environment to replace
its complete step implementation with a function. The function receives the environment
as its first argument and the action batch as its second argument. It is bound once
during initialization, so callers continue to use ``env.step(action)``.

For example, this function delegates to the standard implementation and scales its rewards:

.. code-block:: python

    from isaaclab.envs import ManagerBasedRLEnv

    def custom_step(env, action):
        observations, rewards, terminated, truncated, extras = ManagerBasedRLEnv.step(env, action)
        return observations, 2.0 * rewards, terminated, truncated, extras

    env_cfg.step_fn = custom_step
    env = ManagerBasedRLEnv(cfg=env_cfg)

Use a module-level function or its ``module:qualname`` string reference. Closures and partial functions
cannot be reconstructed from configuration dumps; keep runtime dependencies in the workflow. The deprecated
Warp frontend rejects custom step functions and caller-owned resets.

The default ``step`` and ``step_without_reset`` share ``step_physics`` for action processing, backend
batching, rendering, and scene updates. Each step explicitly orders manager computations and observations;
only the default step resets completed episodes. Custom steps can reuse ``step_physics`` or write their
own physics loop when they need work between substeps.

Custom steps start with single-substep physics calls and own their decimation loop. Calling
``step_physics`` explicitly delegates actions and decimation to the backend when compatible.
Both built-in steps use this shared operation.

LEAPP export selects an explicit step before construction: annotation runs on the first action
application, while subsequent physics substeps read fresh state. Training-only terms are omitted
in configuration. It does not wrap action-manager methods or change their capture capability.
Capability describes whether an operation supports graph capture; the step owns where it executes.
The :ref:`recorder-capture` example shows the usual control-step capture sequence with explicit
export and reset.

For recording at control-step boundaries, set ``env_cfg.step_fn = ManagerBasedRLEnv.step_without_reset``
before construction and capture around ``env.step``. The caller then owns both task and visualizer-requested resets.
Returned observations describe the completed transition, so no extra terminal-observation evaluation is needed.
Commands and interval events run before post-step capture.

Terminal-observation capture is a rollout requirement, not a task setting. Entry points request it
with ``gym.make(task, cfg=env_cfg, compute_final_obs=True)`` when the learner needs pre-reset observations
in ``extras["final_obs"]``. RSL-RL takes the choice from its runner configuration; TorchRL and SB3 training
request it for timeout bootstrapping. Recording steps already return the completed transition.
Custom steps own their reset semantics, so the environment does not advertise the default step's
``autoreset_mode`` metadata when ``step_fn`` is set.

Dataset recording is explicit. Environments do not construct a recorder manager or dispatch
capture callbacks during step, reset, reset_to, or close. Recording workflows own their episode
storage, initial-state capture after reset, success classification, export, and file closure.
See :ref:`recorder-capture` for the dataset API and migration.

Calling ``env.step(action)`` inside the custom function recurses; use the explicit class
method call shown above when delegating to the standard implementation. Leaving
``step_fn=None`` uses the environment class's step method, including subclass overrides.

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
