* Added :class:`~isaaclab_newton.sensors.TactileSensor`, :class:`~isaaclab_newton.sensors.TactileSensorCfg`,
  and :class:`~isaaclab_newton.sensors.TactileSensorData` wrapping Newton's experimental
  :class:`newton.sensors.SensorTactile` for hydroelastic normal surface deformation sensing
  and optional 2D max-pooled tactile maps.
* Updated :class:`~isaaclab_newton.physics.HydroelasticSDFCfg` to expose the full Newton 1.9
  ``HydroelasticSDF.Config`` options (``normal_matching``, ``anchor_contact``, ``moment_matching``,
  ``pressure_func``, ``pressure_data``, ``mc_edge_clamp_min``, and ``generate_damping``).
