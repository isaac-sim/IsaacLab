* Added support for Isaac Sim surface-gripper prims to :class:`~isaaclab_newton.assets.SurfaceGripper`. A ``prim_path``
  that selects one places a cup at each of its attachment points and keeps those joints out of the Newton import.
  The cups share the tool's seal gains, so a tool holds and stays stable the same way with any number of cups.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.register_import_exclusion` to keep an owner's prims out of the
  Newton import.
