* Changed the ``rtx`` renderer preset to always select :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`. It
  selected the Isaac RTX renderer when Kit was running. Camera tasks run with Isaac Sim PhysX or the Kit visualizer
  must select ``renderer=newton_warp``.
* Changed humanoid teleoperation preparation to prepare the OvPhysX default when a task leaves ``sim.physics`` unset.
* Changed the G1 locomanipulation XR head panels to stop isolating the camera from SceneUI, since that required the
  removed Isaac RTX camera renderer.
* Changed the H2 Sharpa pack and pick-and-place tasks to :class:`~isaaclab_ov.physics.OvPhysxCfg`, so their OVRTX
  cameras run without Kit.
