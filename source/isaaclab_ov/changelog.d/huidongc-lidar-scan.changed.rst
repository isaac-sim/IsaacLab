* **Breaking:** Changed ``instant_lidar`` to default to ``False``, so rays are spread across the lidar frame instead of emitted in one render step.
  Set ``instant_lidar=True`` on the config passed to ``spawn_lidar`` to restore a complete scan per capture.
* Changed lidar capture to copy the newest complete scan. OVRTX 1.0 and newer copy that frame directly.
  Older OVRTX skips one unmapped in-progress frame and copies the previous complete frame.
  A second map failure is raised. When a step has no frames, or the only candidate frame is incomplete, the previous returns stay in place.
  A partial or unmapped point cloud is no longer copied from a CPU fallback.
* Removed the authored ``cameraSensorType`` attribute from spawned OmniLidar prims.
