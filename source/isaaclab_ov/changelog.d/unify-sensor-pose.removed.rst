* **Breaking:** Removed ``OVRTXRenderer.update_lidar``. Use ``update_sensor_pose`` with the same lidar path,
  positions, and orientations. For keyword calls, rename ``data_path=`` to ``render_data=``.
