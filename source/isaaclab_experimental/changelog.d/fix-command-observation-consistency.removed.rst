* **Breaking:** Removed the required ``CommandTerm._update_command()`` hook. Delete empty overrides.
  For stateful commands, move the update into ``compute(self, dt)`` after ``super().compute(dt)``.
