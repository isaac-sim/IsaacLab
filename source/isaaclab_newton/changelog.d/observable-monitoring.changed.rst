* **Breaking:** Changed ``NewtonSolver.check_step(debug)`` to ``check_step()`` for mandatory completion checks and
  removed ``NewtonSolver.diagnostic_kinds`` and ``init_diagnostics``; custom solvers report optional diagnostics
  through a :class:`~isaaclab_newton.physics.monitors.NewtonMonitor`.
