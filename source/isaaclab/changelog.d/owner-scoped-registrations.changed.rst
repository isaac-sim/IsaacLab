* Changed :meth:`~isaaclab.physics.PhysicsManager.register_callback` and the debug-visualization registry so that a
  bound method's object owns its registration: they hold the object weakly and end the registration when the object
  is freed.
* **Breaking:** Changed ``VisMarkerRegistry.add_debug_vis_callback`` to keep one registration per owner and return
  nothing, and ``VisMarkerRegistry.clear_debug_vis_callback`` to find the registration by its owner. Owners do not
  store a ``_debug_vis_handle``; call ``add_debug_vis_callback(owner)`` and ``clear_debug_vis_callback(owner)``.
