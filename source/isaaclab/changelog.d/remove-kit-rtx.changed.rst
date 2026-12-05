* Changed the default camera renderer to :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`. A
  :class:`~isaaclab.sensors.CameraCfg` without ``renderer_cfg`` used the Isaac RTX renderer.
* Changed :func:`~isaaclab.app.launch_simulation` so cameras no longer start Kit.
