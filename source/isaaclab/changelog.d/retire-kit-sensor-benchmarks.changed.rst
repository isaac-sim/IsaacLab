* Changed ``isaaclab microbenchmark`` to reject ``physics=physx`` for sensors before launching a child process.
  Use ``physics=ovphysx``, ``physics=newton_mjwarp`` or ``physics=newton_kamino`` for sensors.
  The ``physics=physx`` selector still works for asset benchmarks.
* **Breaking:** Removed the unused ``add_device`` and ``env_spacing`` benchmark helper arguments.
  Omit both arguments. Sensor benchmarks always accept ``--device`` and contact scenes use 2 m spacing.
