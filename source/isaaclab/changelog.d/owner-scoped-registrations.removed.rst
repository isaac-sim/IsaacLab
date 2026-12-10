* **Breaking:** Removed the ``__del__`` methods of :class:`~isaaclab.assets.AssetBase`,
  :class:`~isaaclab.sensors.SensorBase`, :class:`~isaaclab.managers.ManagerBase`,
  :class:`~isaaclab.managers.ActionTerm` and :class:`~isaaclab.managers.CommandTerm`, which only ended registrations
  that end with their owner. Subclasses drop their ``super().__del__()`` calls.
* **Breaking:** Removed ``PhysicsManager.safe_callback_invoke`` and the ``wrap_weak_ref`` argument of
  :meth:`~isaaclab.physics.PhysicsManager.register_callback`. Register the callback directly: a bound method's object
  owns its registration, and the PhysX manager stores the exceptions of the callbacks it subscribes.
