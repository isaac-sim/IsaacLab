* **Breaking:** Removed ``MJWarpSolverCfg.default_actuator_gear`` and ``MJWarpSolverCfg.actuator_gears``, which Newton's
  MuJoCo solver no longer supports and which had no effect. Delete them from your configuration; to change the joint
  drive strength, set the stiffness, damping and effort limits in the actuator configuration.
