* **Breaking:** Updated Newton for MuJoCo and MuJoCo Warp 4.1.0, with the CUDA 12 build of Warp 1.20
  and Newton USD schemas 0.8. Removed ``NewtonManager.request_extended_contact_attribute``; use solver
  observables or contact sensors for contact forces. Removed ``NewtonManager.request_extended_state_attribute``;
  request ``body_qdd`` or ``body_parent_f`` through ``NewtonManager.request_solver_observables`` instead.
  IMU, PVA, and joint-wrench readings now use those solver outputs, including with MuJoCo sensors disabled. Renamed ``NewtonCollisionPipelineCfg.soft_contact_margin``
  to ``soft_contact_gap`` to match Newton's detection-only gap setting.
* **Breaking:** Removed ``MJWarpSolverCfg.update_data_interval`` and the ignored ``ls_parallel`` option.
  Newton synchronizes state on every solver step and infers world separation from the model. Remove
  those options from task configurations; use ``ls_iterations`` to tune iterative line search.
  MuJoCo CPU simulation now requires a single-world model instead of simulating only template world 0.
* **Breaking:** Removed ``MujocoCollisionCfg.solmix`` because MuJoCo 4.1 removed per-collider mixing weights.
  Equal-priority colliders use equal weights; use ``priority`` to prefer one collider's contact parameters.
* **Breaking:** Removed ``KaminoPADMMCfg.compl_tolerance``. Newton's P-ADMM solver now converges
  using only primal and dual residuals; remove the obsolete setting from task configurations.
