* Batched pending camera, lidar, marker and body transforms into one write per OVRTX renderer before capture.
  Reused transform bindings and GPU buffers when cameras updated at different rates.
  Computed lidar poses on the renderer's Warp stream so separate Torch streams could not leave stale poses.
  Direct callers of ``update_camera`` and ``update_lidar`` must keep pose arrays unchanged until submission.
  Scene updates queue body and marker transforms; camera and lidar captures submit the combined batch.
