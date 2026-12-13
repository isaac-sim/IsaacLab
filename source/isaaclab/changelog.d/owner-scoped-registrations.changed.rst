* Changed :meth:`~isaaclab.physics.PhysicsManager.register_callback` to take an explicit ``owner``. The registration
  ends at the next safe point after the owner is freed, or through
  :meth:`~isaaclab.physics.PhysicsManager.deregister_owner`; without an owner it lasts until it is deregistered.
  Assets, sensors, managers and the scene register with ``owner=self``.
* Changed ``ArticulationActuatorControl`` to hold its articulation weakly, since the articulation owns its control.
  Backends pass the articulation itself.
* Changed assets and sensors to restore their current debug visualization when they initialize again, instead of
  resetting it to ``cfg.debug_vis``.
* **Breaking:** Changed ``VisMarkerRegistry.add_debug_vis_callback`` to keep one registration per owner and return
  nothing, and ``VisMarkerRegistry.clear_debug_vis_callback`` to find the registration by its owner. Owners do not
  store a ``_debug_vis_handle``; call ``add_debug_vis_callback(owner)`` and ``clear_debug_vis_callback(owner)``.
* **Breaking:** Changed :class:`~isaaclab.scene.InteractiveScene`, :class:`~isaaclab.assets.AssetBase`,
  :class:`~isaaclab.sensors.SensorBase` and every asset and sensor to take the simulation they belong to as a
  required constructor argument, and the scene to pass its simulation to every entity it builds. They no longer look
  up ``SimulationContext.instance()``. Pass the simulation context after the configuration:
  ``InteractiveScene(cfg, sim)``, ``Articulation(cfg, sim)`` or ``instantiate(cfg, sim)``; subclasses take ``sim``
  after ``cfg`` and forward it to ``super().__init__(cfg, sim)``. :class:`~isaaclab.assets.Asset`, the scene and
  sensors author on ``sim.stage`` instead of the current stage.
