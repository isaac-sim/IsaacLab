* Removed ``ReachRLEnv`` and the ``curriculum_after_steps``, ``curriculum_action_rate``, and ``curriculum_joint_vel``
  fields of the MDP2 ``ReachEnvCfg``: the ``reward_schedule`` event and the ``action_rate_scale`` and
  ``joint_vel_scale`` quantities of the Reach task replace them.
