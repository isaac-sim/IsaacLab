* **Breaking:** Renamed ``update_camera`` to ``update_sensor_pose`` and removed its intrinsics argument.
  Pass calibration separately to ``update_sensor_intrinsics`` (formerly ``update_camera_intrinsics``)
  with ``ProxyArray`` wrappers for both the intrinsic matrices and physical projection parameters.
  Custom :class:`~isaaclab.renderers.BaseRenderer` subclasses must implement ``update_sensor_pose``
  before they can be instantiated. Subclasses that support runtime calibration should access
  each calibration array through its ``.warp`` or ``.torch`` view in ``update_sensor_intrinsics``.
