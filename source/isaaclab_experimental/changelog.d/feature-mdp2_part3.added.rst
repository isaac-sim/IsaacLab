* Added :attr:`~isaaclab_experimental.mdp2.ObservationGroup.shape`, which observes a concatenated group in a shape,
  such as stacked camera frames of shape ``(channels, height, width)`` for a convolutional policy.
* Added :data:`~isaaclab_experimental.mdp2.mdp.reset_joints`, which sets the joint state to its default times a
  uniform ``scale`` plus a uniform ``offset``, each a (position, velocity) pair of ranges.
* Added :attr:`~isaaclab_experimental.mdp2.Term.params`, defaults of params that a use may leave out, also for
  ``wp.func`` hooks.
* Added build errors for an input, output, or param that no hook of a term takes, which MDP2 silently dropped, so a
  misspelled param no longer leaves its default in place. Errors name the arguments the term takes.
* Added ``MISSING`` uses to MDP2 tasks: a base task leaves them for the tasks built on it to set, and the builder
  reports those left unset. :func:`~isaaclab_experimental.mdp2.compose` lets a later part fill them.
* Added :data:`~isaaclab_experimental.mdp2.MISSING`, :data:`dataclasses.MISSING` typed so that type checkers accept it
  as a placeholder in a task's dicts of uses and in config fields.
* Added :attr:`~isaaclab_experimental.mdp2.ObservationGroup.history_by_step` and
  :attr:`~isaaclab_experimental.mdp2.ObservationGroup.history_newest_first`, MDP1's ``history_order="time"`` and
  ``history_newest_first``: a concatenated group can hold its histories step by step, as
  ``(history_length, columns)``, and any group from the current step back. The spec's
  :class:`~isaaclab_experimental.mdp2.Columns` give the columns of the first step of a history in the buffer, the
  ``stride`` to the next step, and ``newest_first``, instead of ``size`` and the columns of the whole history.
* Added :meth:`~isaaclab_experimental.envs.MDP2Env.checkpoint` and :meth:`~isaaclab_experimental.envs.MDP2Env.restore`,
  with :func:`~isaaclab_experimental.mdp2.checkpoint` and :func:`~isaaclab_experimental.mdp2.restore`, so that a resumed
  training run continues its curricula: they keep :data:`~isaaclab_experimental.mdp2.steps` and the term state declared
  :attr:`~isaaclab_experimental.mdp2.State.checkpoint`, which the ``difficulty_scheduler``, ``step_threshold``, and
  ``terrain_levels`` curricula declare.
* Added :attr:`~isaaclab_experimental.mdp2.Reward.scale`, a field of one value per world that multiplies the reward,
  so that a curriculum ramps a reward the way it scales observation noise, and
  :data:`~isaaclab_experimental.mdp2.mdp.interpolate`, which ramps a value with a curriculum. The
  :data:`~isaaclab_experimental.mdp2.mdp.difficulty_scheduler` also keeps its ``fraction``, the mean difficulty over
  ``max_difficulty`` before ``min_progress`` holds it back, as MDP1's ``difficulty_frac``.
* Added :data:`~isaaclab_experimental.mdp2.steps`, the control steps since the MDP started, which resets keep, and
  :data:`~isaaclab_experimental.mdp2.mdp.step_threshold`, a reset event whose ``fraction`` turns from 0 to 1 at each
  world's first reset after a number of steps, like MDP1's ``modify_reward_weight``.
* Added the :data:`~isaaclab_experimental.mdp2.mdp.terrain_levels` terrain curriculum, which demotes each world
  below its own ``demote_distance``, and the :data:`~isaaclab_experimental.mdp2.mdp.distance_from_origin` and
  :data:`~isaaclab_experimental.mdp2.mdp.commanded_distance` terms, with writable ``env_origins`` and the
  ``level_origins`` of generated terrains in the MDP2 scene data.
* Added ray casters to the MDP2 scene data, as ``pos_w`` and ``ray_hits_w``, and the
  :data:`~isaaclab_experimental.mdp2.mdp.height_scan` observation term.
* Added :data:`~isaaclab_experimental.mdp2.mdp.joint_deviation_l2`, the sum of the squared deviations of the joint
  positions from their defaults, as MDP1's ``joint_deviation_l2``.
* Added the ``joint_vel_limits`` field of articulations, the solver's joint speed limits, to the scene data of MDP2
  environments.
* Added ``episode_streams`` to :class:`~isaaclab_experimental.envs.MDP2EnvCfg` and
  :meth:`~isaaclab_experimental.mdp2.MDPBuilder.finalize`, which numbers episodes in the order they start and restarts
  a world's random streams at each reset from the number of the episode it starts, so that episode ``k`` draws the
  same values in whichever world runs it, at any number of worlds, as Isaac Lab Arena's variations do. Resets take
  ``options={"episode_number": k}`` to rerun episodes from ``k``, and episode records gain an ``episode_number``
  column to join runs on. Episode records are in double precision, which holds episode numbers above 2**24.
* Added OvPhysX support to :class:`~isaaclab_experimental.envs.MDP2RLEnv`. OvPhysX synchronizes its scene reads and
  writes, so its scene writes, commits, and renders run between the CUDA graphs of a step, and its scene data reads
  the asset data after each physics step and commit, which OvPhysX refreshes only when read.
  :class:`~isaaclab_experimental.mdp2.SceneSchema` states whether a graph can capture the scene's commit.
