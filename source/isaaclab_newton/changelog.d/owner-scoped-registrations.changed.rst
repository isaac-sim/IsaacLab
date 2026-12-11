* Changed the Newton step hooks to take an explicit ``owner``, and solver-output requests and
  :meth:`~isaaclab_newton.physics.NewtonManager.add_imu_sensor` to reference their owner weakly. An owner's hooks,
  IMU sensors and requests end together, at the next step that is not being captured after the owner is freed, or
  through :meth:`~isaaclab.physics.PhysicsManager.deregister_owner`. The step graph is captured again only when a
  hook or sensor ended, and outputs are selected again only when a request ended. Actuator controls register their
  hooks with the articulation as owner.
* **Breaking:** Changed :meth:`~isaaclab_newton.physics.NewtonManager.add_imu_sensor` to require ``owner``,
  ``copy_newton_clone_source`` to require ``sim``, and
  ``newton_physics_replicate`` to take the simulation instead of its stage.
* **Breaking:** Changed the Newton assets and sensors to take the simulation they belong to as a required
  constructor argument, ``Articulation(cfg, sim)``. :class:`~isaaclab_newton.assets.SurfaceGripper` takes it
  positionally instead of as an optional keyword.
