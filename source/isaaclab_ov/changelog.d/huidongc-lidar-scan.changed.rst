* Changed ``instant_lidar`` to default to ``False``, so rays are spread across the lidar frame instead of emitted in one render step.
  Set ``instant_lidar=True`` on the config passed to ``spawn_lidar`` to restore a complete scan per capture.
* Published the newest complete lidar scan and cleared every return when a step has no complete scan.
  A partial or unmapped point cloud is no longer copied from a CPU fallback.
