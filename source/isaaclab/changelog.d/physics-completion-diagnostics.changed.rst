* Changed the ``PhysicsManager.step()`` contract to count only completed physics steps, returning zero during graph
  recording. Outer graph callers must call ``SimulationContext.after_replay(num_steps)`` after every replay,
  including the first, to publish simulation time and check asynchronous failures.
