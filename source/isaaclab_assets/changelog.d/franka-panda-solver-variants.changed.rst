* **Breaking:** Replaced the Franka Panda ``Physics`` variant set with the SimReady ``PhysX``, ``MuJoCo`` and
  ``Newton`` runtime variant sets, each ``Enabled`` or ``Disabled``, so the asset onboards to SimReady unchanged.
  Select a solver with ``spawn.variants.update(FRANKA_PANDA_SOLVER_VARIANTS["mujoco"])`` instead of
  ``spawn.variants["Physics"] = "mujoco"``.
* Moved the Franka Panda arm drive gains for standalone Newton use into the ``Newton`` runtime variant; Lab task
  gains are unchanged.
