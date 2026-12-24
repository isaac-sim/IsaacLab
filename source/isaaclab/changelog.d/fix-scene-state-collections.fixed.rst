* Fixed :meth:`~isaaclab.scene.InteractiveScene.get_state` and :meth:`~isaaclab.scene.InteractiveScene.reset_to`
  ignoring every :class:`~isaaclab.assets.RigidObjectCollection`, so recorded episodes lost the poses and velocities
  of its objects and could not be replayed from them. The state now holds them under ``rigid_object_collection``.
  Restoring a state recorded without this entry into a scene with a collection raises a ``KeyError``, so datasets of
  such scenes must be recorded again.
