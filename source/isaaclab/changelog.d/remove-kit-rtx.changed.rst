* Changed the default camera renderer to :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`. A
  :class:`~isaaclab.sensors.CameraCfg` without ``renderer_cfg`` used the Isaac RTX renderer.
* Changed the default physics to :class:`~isaaclab_newton.physics.NewtonCfg`. A
  :class:`~isaaclab.sim.SimulationCfg` without ``physics`` used Isaac Sim PhysX and started Kit.
* Changed :func:`~isaaclab.app.launch_simulation` so cameras and a missing physics configuration no longer start
  Kit. Runs that start Kit for another reason, such as Isaac Sim PhysX or the Kit visualizer, must render cameras
  with :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`.
