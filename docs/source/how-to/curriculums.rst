:orphan:

Curriculum Utilities
====================

.. currentmodule:: isaaclab.envs.mdp.curriculums

Curriculum terms change an environment as training progresses. Pass these helpers
to :class:`~isaaclab.managers.CurriculumTermCfg`:

* :class:`modify_reward_weight` changes a reward's weight.
* :class:`modify_env_param` changes an environment parameter.
* :class:`modify_term_cfg` changes a manager term's configuration.

.. dropdown:: Full source for curriculum utilities
   :icon: code

   .. literalinclude:: ../../../source/isaaclab/isaaclab/envs/mdp/curriculums.py
      :language: python


Modifying Reward Weights
------------------------

The class :class:`modify_reward_weight` updates the weight of a reward term after a specified number of environment
steps. This can be passed directly as the ``func`` in a ``CurriculumTermCfg``.

.. literalinclude:: ../../../source/isaaclab/isaaclab/envs/mdp/curriculums.py
   :language: python
   :pyobject: modify_reward_weight

**Usage example**:

.. code-block:: python

   from isaaclab.managers import CurriculumTermCfg
   import isaaclab.envs.mdp as mdp

   # After 100k steps, set the "sparse_reward" term weight to 0.5
   sparse_reward_schedule = CurriculumTermCfg(
       func=mdp.modify_reward_weight,
       params={
           "term_name": "sparse_reward",
           "weight": 0.5,
           "num_steps": 100_000,
       }
   )


Dynamically Modifying Environment Parameters
--------------------------------------------

The class :class:`modify_env_param` is a :class:`~isaaclab.managers.ManagerTermBase` subclass that lets you target any
dotted attribute path in the environment and apply a user-supplied function to compute a new value at runtime. It
handles nested attributes, dictionary keys, list or tuple indexing, and respects a ``NO_CHANGE`` sentinel if no update
is desired.

.. literalinclude:: ../../../source/isaaclab/isaaclab/envs/mdp/curriculums.py
   :language: python
   :pyobject: modify_env_param

**Usage example**:

.. code-block:: python

   import torch
   from isaaclab.managers import CurriculumTermCfg
   import isaaclab.envs.mdp as mdp

   def resample_friction(env, env_ids, old_value, low, high, num_steps):
       # After num_steps, sample a new friction coefficient uniformly
       if env.common_step_counter > num_steps:
           return torch.empty((len(env_ids),), device="cpu").uniform_(low, high)
       return mdp.modify_env_param.NO_CHANGE

   friction_curriculum = CurriculumTermCfg(
       func=mdp.modify_env_param,
       params={
           "address": "event_manager.cfg.object_physics_material.func.material_buckets",
           "modify_fn": resample_friction,
           "modify_params": {
               "low": 0.3,
               "high": 1.0,
               "num_steps": 120_000,
           }
       }
   )


Modify Term Configuration
-------------------------

The subclass :class:`modify_term_cfg` provides a more concise style address syntax, using consistent with hydra config
syntax. It otherwise behaves identically to :class:`modify_env_param`.

.. literalinclude:: ../../../source/isaaclab/isaaclab/envs/mdp/curriculums.py
   :language: python
   :pyobject: modify_term_cfg

**Usage example**:

.. code-block:: python

   def override_command_range(env, env_ids, old_value, value, num_steps):
       # Override after num_steps
       if env.common_step_counter > num_steps:
           return value
       return mdp.modify_term_cfg.NO_CHANGE

   range_override = CurriculumTermCfg(
       func=mdp.modify_term_cfg,
       params={
           "address": "commands.object_pose.ranges.pos_x",
           "modify_fn": override_command_range,
           "modify_params": {
               "value": (-0.75, -0.25),
               "num_steps": 12_000,
           }
       }
   )


Terrain Levels for Velocity Tracking
------------------------------------

The velocity-tracking locomotion tasks move each robot between the difficulty levels of a generated terrain when
its episode ends. Two terms in ``isaaclab_tasks.core.velocity.mdp`` do this; both promote a robot that walked far
enough from its terrain origin to leave the sub-terrain and differ in when they demote it:

* ``terrain_levels_vel`` demotes a robot that is closer to its origin than half of its last command times the
  maximum episode length. The task configurations use it by default.
* ``terrain_levels_commanded_distance`` demotes a robot whose path during the episode is shorter than a fraction of
  the distance its commands asked for. The velocity command term integrates both distances every step
  (:attr:`~isaaclab.envs.mdp.commands.UniformVelocityCommand.commanded_distance` and
  :attr:`~isaaclab.envs.mdp.commands.UniformVelocityCommand.traveled_distance`), so the comparison follows every
  command resampled during the episode, stops when the episode ends early, and does not penalize a robot for
  turning while it tracks a yaw-rate command.

**Usage example**:

.. code-block:: python

   from isaaclab.managers import CurriculumTermCfg

   import isaaclab_tasks.core.velocity.mdp as mdp

   # demote robots that covered less than half of the distance their commands asked for
   terrain_levels = CurriculumTermCfg(
       func=mdp.terrain_levels_commanded_distance,
       params={"command_name": "base_velocity", "demotion_ratio": 0.5},
   )
