* **Breaking:** Updated Newton and MuJoCo dependencies for native convex-hull MPM colliders. Removed
  ``NewtonManager.request_extended_contact_attribute``; request contact forces through solver observables
  or a contact sensor. Renamed ``NewtonCollisionPipelineCfg.soft_contact_margin`` to ``soft_contact_gap``
  to match Newton's detection-only gap setting.
