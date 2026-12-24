* Fixed the sign of the contact force feedback in
  :class:`~isaaclab_newton.envs.mdp.NewtonOperationalSpaceControllerAction` (``use_wrench_feedback``). The term passed
  the force acting on the end-effector to the controller instead of the force that the end-effector exerts, so a higher
  contact force increased the commanded effort.
