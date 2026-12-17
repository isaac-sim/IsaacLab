* **Breaking:** Migrated steering-wheel generation and GR00T rollout to OVPhysX and OVRTX.
  Install with ``--extra ov``, select ``--device cuda:0`` and remove ``--kit_args`` and ``--sensor_camera_view``.
  Configure ``scene.robot_pov_cam`` instead of calling ``add_robot_pov_cam``. Regenerate SDG recordings
  without table states. Use ``lookahead_point`` for path projection instead of ``find_nearest`` or
  ``get_segment_by_distance``.
* Corrected drift during release and aligned oblique approaches with the destination table.
