* Changed :class:`~isaaclab.sensors.ExposureCfg` to also set the exposure Newton renderers apply to scene-authored
  dome and distant lights: RTX's default exposure (1/1250), or none when the camera prim has the neutral exposure
  ``mode="neutral"`` authors. PPISP on the deprecated ``CameraCfg.isp_cfg`` path now selects neutral exposure on
  every renderer.
