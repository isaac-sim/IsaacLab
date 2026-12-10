* Removed the deprecated Kit XR OpenXR devices and retargeters from :mod:`isaaclab.devices.openxr`
  (``OpenXRDevice``, ``ManusVive`` and the ``retargeters`` package). Use :class:`~isaaclab_teleop.IsaacTeleopDevice`
  with ``--ovxr``. :mod:`isaaclab.devices.openxr` keeps only the ``XrCfg`` and ``remove_camera_configs`` forwards.
* Removed :mod:`isaaclab.ui.xr_widgets` and ``PinkIKControllerCfg.xr_enabled``, which drew Kit XR widgets.
* Removed the ``xr`` option of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig` and the Kit XR handling of the
  ``/isaaclab/xr/enabled`` and ``/isaaclab/xr/auto_start`` settings in
  :class:`~isaaclab.sim.SimulationContext` and :class:`~isaaclab.markers.VisualizationMarkers`.
