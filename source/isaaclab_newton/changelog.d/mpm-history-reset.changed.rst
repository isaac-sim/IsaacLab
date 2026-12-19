* Changed Newton MPM, alone or as a coupled entry, to restart the solver history of the worlds whose state is
  written, after forward kinematics, so that colliders start from their written poses. Particle writes also
  restart the strain, stress and plastic history of their worlds. Tasks no longer need to call
  :func:`~isaaclab_newton.physics.reset_mpm_solver_state` after writing reset state. Single-world resets run outside
  CUDA graphs. Standalone shared grids retain their history. Multi-world couplers require
  ``separate_worlds=True`` unless both the strain and collider bases store warm starts on particles.
