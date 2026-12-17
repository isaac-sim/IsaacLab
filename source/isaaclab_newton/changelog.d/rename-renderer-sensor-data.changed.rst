* **Breaking:** Renamed the Newton Warp renderer's single-path ``render_data`` parameters to
  ``sensor_data_path``. Change keyword calls such as ``set_outputs(render_data=path, ...)`` to
  ``set_outputs(sensor_data_path=path, ...)``. Positional calls continue to work.
* Renamed the camera render state class to ``NewtonCameraRenderData`` and retained ``RenderData`` as an alias.
