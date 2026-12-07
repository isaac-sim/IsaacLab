* Added :class:`~isaaclab_newton.sensors.TactileSensor`, :class:`~isaaclab_newton.sensors.TactileSensorCfg`,
  and :class:`~isaaclab_newton.sensors.TactileSensorData` wrapping Newton's experimental
  :class:`newton.sensors.SensorTactile` for CUDA-graph-safe hydroelastic normal skin deformation sensing
  and optional 2D max-pooled tactile maps, along with :meth:`~isaaclab_newton.physics.NewtonManager.add_tactile_sensor`
  and :meth:`~isaaclab_newton.physics.NewtonBackend.add_tactile_sensor`.
* Updated :class:`~isaaclab_newton.physics.HydroelasticSDFCfg` to match Newton's ``HydroelasticSDF.Config``
  (removing the dropped ``margin_contact_area`` field and exposing the Newton 1.9 hydroelastic configuration options).
