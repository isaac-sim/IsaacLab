* Added tactile sensing helpers to :mod:`isaaclab_newton.sensors`:
  :func:`~isaaclab_newton.sensors.colorize_deformation_map` for rendering deformation maps,
  :class:`~isaaclab_newton.sensors.TaxelLayout` with :func:`~isaaclab_newton.sensors.load_taxel_layout`
  for loading taxel layouts, and :class:`~isaaclab_newton.sensors.HydroelasticPadSpec` with
  :func:`~isaaclab_newton.sensors.make_hydroelastic_pad_hook` for replacing a rigid fingertip
  collider with a hydroelastic SDF pad at model-build time.
