* Added :class:`~isaaclab_newton.sensors.TactileSensor`, :class:`~isaaclab_newton.sensors.TactileSensorCfg`,
  and :class:`~isaaclab_newton.sensors.TactileSensorData` wrapping Newton's experimental
  :class:`newton.sensors.SensorTactile` for hydroelastic normal surface deformation sensing
  and optional 2D max-pooled tactile maps.
* Updated :class:`~isaaclab_newton.physics.HydroelasticSDFCfg` to expose the remaining Newton 1.9
  ``HydroelasticSDF.Config`` options (``pre_prune_contacts``, ``buffer_mult_broad``,
  ``buffer_mult_iso``, ``buffer_mult_contact``, ``contact_buffer_fraction``,
  ``contact_reduction_hashtable_size_factor``, ``grid_size``, ``moment_matching``,
  ``pressure_func``, ``pressure_data``, ``mc_edge_clamp_min``, and ``generate_damping``).
