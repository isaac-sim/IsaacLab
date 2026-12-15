* Fixed Newton Warp and Newton OptiX camera images saturating to white under scene-authored dome and distant lights
  by scaling the lights by the camera's exposure when they are handed to Newton: RTX's default exposure unless the
  camera prim has the neutral exposure :attr:`~isaaclab.sensors.ExposureCfg.mode` ``"neutral"`` authors. Newton's own default light is not scaled. Scenes
  that authored dome or distant light intensities as Newton radiance (about 1) must use RTX-scale intensities
  (multiply by 1250) or ``ExposureCfg(mode="neutral")``.
