* Added ``Isaac-Cartpole-Camera-MDP2``, which balances the pole from the last two RGB frames of a camera.
* Added ``Isaac-Lift-Franka-MDP2``, MDP1's ``Isaac-Lift-Franka`` written with :mod:`isaaclab_experimental.mdp2`: its
  reset states start most episodes in an aligned pre-grasp of the gripper, through the lift terms
  ``reset_to_grasp`` and ``reset_joints_shared_offset``, and its motion penalties grow with the curriculum through
  :attr:`~isaaclab_experimental.mdp2.Reward.scale`. The lift tasks share ``LIFT_TASK`` and
  ``RESET_STATE_GENERATOR`` of ``mdp2.lift.lift_env_cfg``, as the manager lift tasks share their base config.
* Added the ``Isaac-Reach-SO101-MDP2`` task.
* Added ``ovphysx`` physics presets to the MDP2 Cartpole, Reach, and locomotion tasks, with the values of their core
  counterparts, and the renderer presets of core, ``ovrtx`` among them, to ``Isaac-Cartpole-Camera-MDP2``. The Lift and
  velocity tasks still run on Newton only, as their material and gravity events write Newton's model.
* Added an RSL-RL configuration of ``Isaac-Cartpole-Camera-MDP2`` to the MDP2 package, with 32-step rollouts, in place
  of the core one. The task films the cart-pole on a black background with neutral exposure, and OVRTX renders it in
  RTX Minimal mode with full MDL shading.
