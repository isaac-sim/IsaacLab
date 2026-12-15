* Fixed Newton Warp and Newton OptiX camera images saturating to white under scene-authored dome and distant lights
  by scaling the lights by the camera's exposure when they are handed to Newton: RTX's default exposure unless
  :class:`~isaaclab.sensors.ExposureCfg` is ``"neutral"``. Newton's own default light is not scaled.
