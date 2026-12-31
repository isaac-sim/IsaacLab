* **Breaking:** Fixed :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd` truncating constant
  colors. Float components now produce ``float32`` even for whole values. For ``uint8`` output, pass three integers
  in [0, 255] with ``normalize_rgb=False``. Out-of-range integer colors now raise ``ValueError``.
