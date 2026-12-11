* Moved the MDP2 tasks of :mod:`isaaclab_tasks_experimental.mdp2` to the layout of
  ``isaaclab_tasks.core``, so they can replace it: ``lift_kuka_allegro`` became ``lift`` with
  ``config/kuka_allegro``, ``velocity_flat`` and ``velocity_<robot>`` became ``velocity`` with
  ``config/<robot>``, and the Reach and locomotion robots moved to ``reach/config/<robot>`` and
  ``locomotion/<robot>``. Task IDs are unchanged; update imports of the moved modules.
* Changed the MDP2 Unitree Go2 flat velocity task to build on the shared ``velocity_env_cfg`` task, as the core
  velocity tasks do, instead of the shared task building on Go2's.
* Renamed the MDP2 environment configurations to drop their ``MDP2`` suffix, such as ``AntMDP2EnvCfg`` to
  ``AntEnvCfg``.
* Changed the MDP2 Reach, Lift, and locomotion base tasks to leave the uses that each robot sets ``MISSING`` instead
  of ``None``, and the Lift clearance terms to take the poses they read as inputs.
* Changed the MDP2 Reach tasks to define their scene, physics, and RSL-RL agent configurations instead of importing
  them from MDP1's Reach tasks.
* Changed the MDP2 Reach tasks to disable the robots' collisions and shrink MJWarp's constraint buffers, and the
  Franka to the gripper-only colliders of :data:`~isaaclab_assets.FRANKA_MINIMAL_CFG`.
* Changed the MDP2 Reach RSL-RL agents to train in 300 iterations of four learning epochs, which converge in under
  a minute.
* Changed the MDP2 Reach tasks to raise their motion penalties with a ``step_threshold`` curriculum that scales the
  rewards, in each world at its first reset after 4500 steps, instead of overwriting the reward weights of every world.
* Changed the MDP2 Franka lift to define its robot configuration instead of importing it from MDP1's Lift task.
* Changed the ``abnormal_robot`` term of the MDP2 lift tasks to take ``joint_vel_limits``, the soft or the solver's
  limits, instead of ``soft_joint_vel_limits``, and a ``factor`` on them.
* Changed the MDP2 locomotion and velocity tasks to define their scene, physics, and RSL-RL agent configurations
  instead of importing them from MDP1's tasks. The velocity tasks share one flat scene, without MDP1's ground
  texture and sky.
* Changed the MDP2 Ant and Humanoid tasks to train for 400 and 600 iterations, which reach over 95% of the reward
  of 1000 iterations, on Newton and OvPhysX.
* Changed the MDP2 tasks to play with 16 environments.
