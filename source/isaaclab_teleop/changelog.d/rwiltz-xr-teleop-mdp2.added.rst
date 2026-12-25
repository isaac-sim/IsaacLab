* Added the ``xr`` argument of :func:`~isaaclab_teleop.teleop_action`, with which a headset presents an MDP2 task to
  the operator, and the device reads the operator's hands and controllers through the headset's session, and
  :class:`~isaaclab_teleop.MDP2XrEnv`, the environment of such a task, which prepares the session before the scene
  and shows it every step. ``scripts/environments/teleoperation/teleop_franka_reach_xr_mdp2.py`` moves the hand of
  ``Isaac-Reach-Franka-MDP2`` with the right controller of a headset with them.
