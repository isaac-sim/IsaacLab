* Added ``Isaac-Lift-Franka-MDP2``, MDP1's ``Isaac-Lift-Franka`` written with :mod:`isaaclab_experimental.mdp2`: its
  reset states start most episodes in an aligned pre-grasp of the gripper, through the lift terms
  ``reset_to_grasp`` and ``reset_joints_shared_offset``, and its motion penalties grow with the curriculum through
  :attr:`~isaaclab_experimental.mdp2.Reward.scale`. The lift tasks share ``LIFT_TASK`` and
  ``RESET_STATE_GENERATOR`` of ``mdp2.lift.lift_env_cfg``, as the manager lift tasks share their base config.
