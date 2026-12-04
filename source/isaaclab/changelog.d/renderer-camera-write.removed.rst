* **Breaking:** Removed ``BaseRenderer.update_camera()``. Call ``renderer.write((update,))`` with an
  ``Update`` keyed by the render product path. Supply ``camera:position`` and ``camera:orientation`` columns,
  and include ``camera:intrinsics`` for initial calibration. Custom camera renderers must implement ``write()``.
