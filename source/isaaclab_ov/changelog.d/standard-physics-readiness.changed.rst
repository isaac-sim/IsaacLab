* Unified owned- and shared-stage asset and sensor initialization on ``PhysicsEvent.PHYSICS_READY``
  in callback priority order, removing the separate binding event and consumer registry.
  Deferred render copies were completed before readiness callbacks could author stage writes.
* Migrated contact reporting to the native query/read API so shared-stage render copies no longer
  require early contact binding. Retained force, friction, filtering, history, and contact-point tracking.
  Sensor and filter selections preserve numeric environment order in manually authored scenes without a clone plan.
  ``ContactSensor.contact_view`` now exposes an ovphysx ``Query`` instead of the deprecated ``ContactBinding``.
  Contact-point tracking incurs additional per-body array handling with the current OVPhysX API.
