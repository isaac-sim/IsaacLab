* Changed MPM position and velocity writes to restart particle history in the selected worlds after
  forward kinematics. For a rigid-only reset that also needs to clear particle history, call
  :func:`~isaaclab_newton.physics.reset_mpm_solver_state` with ``flags=StateFlags.PARTICLE``.
  Use independent grids or particle-based warm starts for masked resets. Single-world resets run eagerly.
