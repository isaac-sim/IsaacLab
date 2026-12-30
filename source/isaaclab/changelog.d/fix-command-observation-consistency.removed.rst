* **Breaking:** Removed the command update and compute hooks. Implement ``command`` as a read of the current
  target and state. Use ``_resample_command(env_ids)`` to draw new targets and optional ``record()`` only for
  events or accumulated metrics. Custom environment loops call ``command_manager.record()`` then
  ``command_manager.resample(step)`` once per control step. ``time_left`` is now read-only.
