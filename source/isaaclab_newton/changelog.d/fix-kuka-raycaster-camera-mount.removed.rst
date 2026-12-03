* **Breaking:** Removed ``get_world_poses()`` and ``count`` from the Newton ray casters, which now track their
  mount through a frame view. Read sensor poses from ``sensor.data.pos_w`` and ``sensor.data.quat_w``, and the
  number of mounts from ``sensor.num_instances``.
* **Breaking:** Removed per-world site registration: the ``per_world`` argument of
  :meth:`~isaaclab_newton.physics.NewtonManager.register_site`, the third (world-root sites) result of
  :meth:`~isaaclab_newton.physics.NewtonManager.inject_sites` and the ``env_root_sites`` argument of
  ``replicate_builder_mapping``. Track environment-root frames with :class:`~isaaclab.sim.views.FrameView`
  on the environment-root expression, such as ``"/World/envs/env_.*"``.
