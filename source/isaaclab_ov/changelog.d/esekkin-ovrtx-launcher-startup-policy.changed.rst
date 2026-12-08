* Moved OVRTX startup-mode resolution from :func:`~isaaclab.app.validate_launch` into
  :class:`~isaaclab_ov.app.OvrtxLauncher`, which resolves it when :func:`~isaaclab.app.launch_simulation` starts
  the runtimes, so validation no longer imports runtime launchers. A Minimal OVRTX camera with an HDR input now
  fails in :func:`~isaaclab.app.launch_simulation` instead of :func:`~isaaclab.app.validate_launch`.
