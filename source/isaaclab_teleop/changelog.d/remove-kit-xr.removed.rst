* Removed the deprecated Kit XR path: the ``--xr`` teleoperation mode, the ``use_kit_xr_bridge`` argument of
  :class:`~isaaclab_teleop.IsaacTeleopDevice` and :func:`~isaaclab_teleop.create_isaac_teleop_device`,
  ``XrCameraFeedSession``, ``XrAnchorSynchronizer`` and :mod:`isaaclab_teleop.deprecated.openxr`.
  Use ``--ovxr`` for headset teleoperation.
* Removed the ``enable_dlss_ray_reconstruction`` and ``dlss_exec_mode`` fields of
  :class:`~isaaclab_teleop.XrCameraFeedCfg`. Only the removed Kit camera-feed presenter applied them.
