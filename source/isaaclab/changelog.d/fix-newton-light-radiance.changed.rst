* Changed :class:`~isaaclab.sensors.ExposureCfg` to also set the exposure Newton renderers apply to scene-authored
  dome and distant lights: RTX's default exposure (1/1250) for ``mode="default"``, none for ``mode="neutral"``.
  PPISP on the deprecated ``CameraCfg.isp_cfg`` path now selects neutral exposure on every renderer.
