* Replayed the masked Kamino forward-kinematics reset from a CUDA graph when
  :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph` is on. The FK solver's Gauss-Newton loop then stays on the
  device instead of syncing with the host on every iteration. Other solvers can opt in through the new
  :meth:`~isaaclab_newton.physics.NewtonSolver.supports_reset_capture`.
