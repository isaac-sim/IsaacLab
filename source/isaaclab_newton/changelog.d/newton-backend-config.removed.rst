* **Breaking:** Removed ``NewtonCollisionPipelineCfg.to_pipeline_args()`` and ``to_solver_config()`` on Kamino
  solver configurations. Pass the configurations to ``NewtonCfg`` as usual. For direct Newton integration,
  use ``collision_pipeline_args(cfg)`` from ``isaaclab_newton.physics.newton_backend`` and
  ``kamino_solver_config(cfg, model)`` from ``isaaclab_newton.physics.kamino_solver``. The latter uses the model
  to determine whether loop-closing joints require the forward kinematics solver.
