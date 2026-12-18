* **Breaking:** Renamed ``NewtonWarpRenderer.update_camera`` to ``update_sensor_pose`` and removed its intrinsics argument.
  Pass calibration separately to ``update_sensor_intrinsics`` (formerly ``update_camera_intrinsics``)
  with ``ProxyArray`` wrappers for both the intrinsic matrices and physical projection parameters.
* **Breaking:** Newton now rejects differing pinhole intrinsics when the first capture initializes
  the shared ray field. Use matching calibration across environments or a renderer with per-view intrinsics.
  Direct renderer callers must call ``prepare_capture`` after updating poses and before ``render``.
