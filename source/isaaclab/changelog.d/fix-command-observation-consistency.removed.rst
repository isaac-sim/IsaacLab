* **Breaking:** Removed the command update and compute hooks. Read the current target and state in
  ``command`` and draw targets in ``_resample_command(env_ids)``. In custom loops, call
  ``command_manager.record()`` after physics, before terminations and rewards, and
  ``command_manager.resample(step)`` after resets. Only terms that retain history need ``record()``.
  ``time_left`` is now read-only. Reset starts a full sampling interval.
