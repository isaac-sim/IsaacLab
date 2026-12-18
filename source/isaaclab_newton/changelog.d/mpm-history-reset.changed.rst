* Changed Newton MPM, alone or as a coupled entry, to restart the solver history of the worlds whose state is
  written, after forward kinematics, so that colliders start from their written poses. Particle writes also
  restart the strain, stress and plastic history of their worlds. Tasks no longer need to call
  :func:`~isaaclab_newton.physics.reset_mpm_solver_state` after writing reset state. A grid shared by several
  worlds keeps their history, and a single MPM world resets outside CUDA graphs.
