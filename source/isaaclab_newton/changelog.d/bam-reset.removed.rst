* **Breaking:** Removed ``DriveBam.State.delay_seed`` and ``DriveBam.State.reset_count``. The per-actuator
  ``reset_seed`` array now tracks the sequence on device, initialized from the drive's ``delay_seed``.
