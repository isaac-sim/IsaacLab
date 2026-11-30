* **Breaking:** Updated Newton and MuJoCo Warp to upstream revisions with MuJoCo 4.0.1, Warp 1.19,
  and Newton USD schemas 0.8. Removed ``NewtonManager.request_extended_contact_attribute``; use solver
  observables or contact sensors for contact forces. Renamed ``NewtonCollisionPipelineCfg.soft_contact_margin``
  to ``soft_contact_gap`` to match Newton's detection-only gap setting.
