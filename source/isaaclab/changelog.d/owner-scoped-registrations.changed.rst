* Changed :meth:`~isaaclab.physics.PhysicsManager.register_callback` and the debug-visualization registry so that a
  bound method's object owns its registration: they hold the object weakly and end the registration when the object
  is freed.
* **Breaking:** Changed ``VisMarkerRegistry.add_debug_vis_callback`` to keep one registration per owner and return
  nothing, and ``VisMarkerRegistry.clear_debug_vis_callback`` to find the registration by its owner. Owners do not
  store a ``_debug_vis_handle``; call ``add_debug_vis_callback(owner)`` and ``clear_debug_vis_callback(owner)``.
* **Breaking:** Changed :class:`~isaaclab.scene.InteractiveScene`, :class:`~isaaclab.assets.AssetBase`,
  :class:`~isaaclab.sensors.SensorBase` and every asset and sensor to take the simulation they belong to as a
  required constructor argument, and the scene to pass its simulation to every entity it builds. They no longer look
  up ``SimulationContext.instance()``. Pass the simulation context after the configuration:
  ``InteractiveScene(cfg, sim)``, ``Articulation(cfg, sim)`` or ``instantiate(cfg, sim)``; subclasses take ``sim``
  after ``cfg`` and forward it to ``super().__init__(cfg, sim)``.
