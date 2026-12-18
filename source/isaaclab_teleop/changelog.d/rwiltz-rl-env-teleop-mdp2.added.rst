* Added :func:`~isaaclab_teleop.teleop_action`, which returns the action through which an operator gives actions of
  an MDP2 task: an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that polls an Isaac Capture device where each
  control step starts, at least a control step after the last one, and stands in for the policy for the actions it
  names. Any program that steps the task then runs the teleoperation;
  ``scripts/environments/teleoperation/teleop_franka_reach_mdp2.py`` moves the hand of ``Isaac-Reach-Franka-MDP2``
  from the keyboard with it.
* Added :func:`~isaaclab_teleop.requested_reset`, a termination that ends the episodes whose reset the operator of
  such an action asks for, as time-outs, so that the program that steps the task sees them end.
