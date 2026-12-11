* Changed MJWarp to export kinematic root bodies as MuJoCo mocap bodies by default, which removes their degrees of
  freedom and weld constraints. Such a root can no longer become dynamic at runtime, and contacts see its velocity
  only in friction. Set :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.kinematic_root_mode` to ``"weld"`` to keep
  the previous behavior.
