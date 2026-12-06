* Moved the MDP2 tasks of :mod:`isaaclab_tasks_experimental.mdp2` to the layout of
  ``isaaclab_tasks.core``, so they can replace it: ``lift_kuka_allegro`` became ``lift`` with
  ``config/kuka_allegro``, ``velocity_flat`` and ``velocity_<robot>`` became ``velocity`` with
  ``config/<robot>``, and the Reach and locomotion robots moved to ``reach/config/<robot>`` and
  ``locomotion/<robot>``. Task IDs are unchanged; update imports of the moved modules.
* Changed the MDP2 Unitree Go2 flat velocity task to build on the shared ``velocity_env_cfg`` task, as the core
  velocity tasks do, instead of the shared task building on Go2's.
* Renamed the MDP2 environment configurations to drop their ``MDP2`` suffix, such as ``AntMDP2EnvCfg`` to
  ``AntEnvCfg``, and ``ReachMDP2RLEnv`` to ``ReachRLEnv``.
