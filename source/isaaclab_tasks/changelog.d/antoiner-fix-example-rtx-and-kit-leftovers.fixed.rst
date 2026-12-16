* Fixed ``Isaac-Lift-Soft-Franka`` and ``Isaac-Lift-Cloth-Franka`` diverging to NaN mid-grasp, which crashed the
  soft-lift state machine and was silent in multi-environment runs. The passive mimic finger was undamped and capped
  at 1 N, so it rang against the soft-body contact feedback; it now has damping and the asset's default effort limit.
