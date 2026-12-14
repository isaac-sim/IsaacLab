* Changed :class:`~isaaclab_ov.renderers.ovrtx_lidar_sensor.OVRTXLidar` reads to step the engine through
  :meth:`~isaaclab_ov.renderers.OVRTXRenderer.render_batch`, as camera reads do. The method now takes lidar render
  product paths. The lidar sensor copies its due environments from the newest scan.
