* Batched pending camera, lidar, marker and body transforms into one write per OVRTX renderer before capture.
  Direct callers of ``update_camera`` and ``update_lidar`` must keep pose arrays unchanged until submission.
  Call ``update_transforms()`` to submit queued poses without a capture or a render context update.
