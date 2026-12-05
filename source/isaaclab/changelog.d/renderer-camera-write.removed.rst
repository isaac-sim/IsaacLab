* **Breaking:** Removed ``BaseRenderer.update_camera()`` and ``BaseRenderer.update_camera_intrinsics()``. Call
  ``renderer.write((update,))`` with an
  ``Update`` keyed by the render product path. Supply ``camera:position`` and ``camera:orientation`` columns,
  and include ``camera:intrinsics`` for initial calibration. For runtime calibration, send ``camera:intrinsics``
  and ``camera:projectionParameters`` together. Custom camera renderers must implement ``write()``.
