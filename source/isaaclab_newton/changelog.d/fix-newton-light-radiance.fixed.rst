* Fixed Newton Warp and Newton OptiX camera images saturating to white under scene-authored dome and distant lights
  by rendering them with the camera's exposure, RTX's default unless :class:`~isaaclab.sensors.ExposureCfg` is
  ``"neutral"``. Newton's ``SensorCamera.RenderConfig.exposure`` is backported until
  `newton-physics/newton#6059 <https://github.com/newton-physics/newton/pull/6059>`_ is released.
