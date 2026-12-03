* Changed lidar capture to copy the newest complete scan. OVRTX 1.0 and newer copy that frame directly.
  Older OVRTX skips one unmapped in-progress frame and copies the previous complete frame.
  A second map failure is raised. When a step has no frames, or the only candidate frame is incomplete, the previous returns stay in place.
  Recoverable CUDA map errors use CPU readback only when the frame is known to be complete.
