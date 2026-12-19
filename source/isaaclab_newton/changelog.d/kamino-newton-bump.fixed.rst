* Fixed root velocities of floating-base articulations under Kamino, which reported the root joint's anchor velocity
  instead of the center-of-mass twist (newton-physics/newton#5998).
* Fixed :attr:`~isaaclab_newton.physics.KaminoPADMMSolverCfg.angular_velocity_damping` having no effect; it is now a
  damping rate [1/s] (newton-physics/newton#5969).
