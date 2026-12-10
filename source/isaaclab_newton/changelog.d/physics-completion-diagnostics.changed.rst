* **Breaking:** Changed ``NewtonSolver.check_step(captured, debug)`` to ``check_step(debug)``; custom solvers must
  remove the ``captured`` argument and capture guard because the manager checks only completed work. Changed
  ``NewtonBackend.step()`` to return ``None`` rather than a capture flag. ``NewtonManager.step()`` now returns zero
  during graph recording; outer graph callers must call ``SimulationContext.after_replay(num_steps)`` after every
  replay, including the first. Backports require these caller updates alongside the diagnostics changes.
