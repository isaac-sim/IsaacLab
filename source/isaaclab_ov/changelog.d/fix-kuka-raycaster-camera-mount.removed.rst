* **Breaking:** Removed ``get_world_poses()`` and ``count`` from the OVPhysX ray casters, which now track their
  mount through a frame view. Read sensor poses from ``sensor.data.pos_w`` and ``sensor.data.quat_w``, and the
  number of mounts from ``sensor.num_instances``.
