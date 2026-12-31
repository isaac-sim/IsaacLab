* Articulation and rigid object data now expose ``pose_version`` for invalidating derived values after a pose write or simulation update.
* CUDA graphs that read a warmed root pose or heading now follow pose writes and simulation updates.
  After capture, the asset refreshes its root pose during each update because the native binding synchronizes the host.
