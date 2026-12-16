* **Breaking:** Replaced ``create_lidar_render_data(cfg, paths, num_envs)`` with
  ``create_render_data(spec, data_path=path)`` for OVRTX lidar registration. Pass a ``SensorRenderSpec`` with a
  lidar configuration and use the registered path for ``update_lidar``, ``render_lidar``, and ``cleanup``.
